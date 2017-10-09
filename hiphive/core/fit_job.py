import numpy as np
import pickle
from scipy.linalg import eig, block_diag

from hiphive.core.force_constant_model import ForceConstantModel as FCM
from hiphive.calculators import FCMCalculator

from hiphive.core.utilities import fcdict_to_arrays
from hiphive.fitting.fit_methods import (fit_L2, fit_lasso,
                                         fit_bayesian_ridge, fit_ardr)


length_scale = 0.10
'''float : normalization constant'''


class HiPhive:
    '''This class serves as a high-level interface for training force constant
    potentials. It provides functionality e.g., for maintaining a set of
    training structures and accessing parameter sets.

    Attributes
    -----------
    fcp : :class:`hiphive.ForceConstantPotential` object
        force constant potential object which serves as the basis for
        everything done in FitJob
    atoms_list : list of ASE Atoms object
        training set of structures; each structure should contain two
        supplementary per-atom array named 'forces' and 'displacements',
        respectively.

    Todo
    -----
    * Fix normalization vector and apply it correctly to fit matrices
    * Allow user to specify whether parameters or irreducible_parameters should
      be used
    * Allow user to specify normalization length
    * Consider getters/setters for parameters
    * Add user friendly functionality
    '''

    def __init__(self, fcp, atoms_list=[]):
        self._fcp = fcp

        self._structure_list = []
        for atoms in atoms_list:
            self.add_structure(atoms)

        self._M_list = []
        self._forces_list = []

        # setup irreducible parameters
        constraint_matrices = fcp.get_sum_rule_constraint_matrices()
        self._hyper_vectors = get_hyper_vectors(constraint_matrices)
        self._irreducible_parameters = np.zeros((
            self._hyper_vectors.shape[0],))
        self._parameters = np.zeros((self._hyper_vectors.shape[1],))

        # self._set_scale_vector()

    @staticmethod
    def load_from_file(f):
        '''Load a HiPhive object from a pickle file.

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to load from (file object)

        Returns
        -------
        HiPhive object
            the original object as stored in the file
        '''
        if isinstance(f, str):
            return pickle.load(open(f, 'rb'))
        else:
            try:
                return pickle.load(f)
            except:
                raise Exception('Failed loading from file.')

    def save_to_file(self, f):
        '''Save a HiPhive instance to a pickle file, e.g., for restarting a job
        at a later time.

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to load from (file object)
        '''
        if isinstance(f, str):
            pickle.dump(self, open(f, 'wb'))
        else:
            try:
                pickle.dump(self, f)
            except:
                raise Exception('Failed writing to file.')

    def add_structure(self, atoms):
        '''Add a structure to the training set.

        Parameters
        ----------
        atoms : ASE Atoms object
            the structure to be added; the Atoms object must contain
            supplementary per-atom arrays with displacements and forces
        '''

        atoms_copy = atoms.copy()
        if 'displacements' not in atoms_copy.arrays.keys():
            print('Warning: Skipping atoms object, no displacements found')
            return
        if 'forces' not in atoms_copy.arrays.keys():
            if atoms.calc is None:
                print('Warning: Skipping atoms object, no forces found')
                return
            else:
                atoms_copy.new_array('forces', atoms.get_forces())

        structure = FitStructure(atoms_copy)
        self._structure_list.append(structure)

    def update_fit_data(self):
        '''Update the fit (`M`) matrices'''
        for structure in self._structure_list:
            if not structure.fit_ready:
                M = self._compute_single_cluster_matrix(structure.atoms)
                structure.set_fit_matrix(M)

    def get_fit_data(self):
        '''Return fit data for all structures. The sampling matrices (`M`) and
        target forces for all structures are stacked into numpy arrays.

        Returns
        -------
        numpy array, numpy array
            sampling (cluster) matrices and target forces for all structures
            stacked into single arrays, respectively
        '''
        M_list = [s.fit_matrix for s in self._structure_list if s.fit_ready]
        f_list = [s.forces.flatten()
                  for s in self._structure_list if s.fit_ready]

        if len(M_list) == 0:
            print('No fit data available')
            return None, None
        return np.vstack(M_list), np.hstack(f_list)

    def train(self, method='least-squares', update_parameters=True):
        '''Train irreducible parameters using available data.

        Parameters
        ----------
        method : string
            method to be used for training; options include 'least-squares',
            'brr' (Bayesian ridge regression), 'arr' (automatic relevance
            determination regression), and 'lasso'
        update_parameters : boolean
            set this parameter to False in order to prevent overwriting the
            parameters that are currently stored in the `HiPhive` object.
        '''
        if method == 'least-squares':
            irr_params = fit_L2(*self.get_fit_data())
        elif method == 'brr':
            irr_params = fit_bayesian_ridge(*self.get_fit_data())
        elif method == 'lasso':
            irr_params = fit_lasso(*self.get_fit_data())
        elif method == 'ardr':
            irr_params = fit_ardr(*self.get_fit_data())
        else:
            raise Exception('Unknown optimization algorithm.')
        if update_parameters:
            self.set_irreducible_parameters(irr_params)
        return irr_params

    def set_irreducible_parameters(self, irreducible_parameters):
        '''Update irreducible parameters (as well as the full set of
        parameters).

        Parameters
        ----------
        irreducible_parameters : numpy array
            set of irreducible parameters
        '''
        assert irreducible_parameters.shape == \
            self._irreducible_parameters.shape
        self._irreducible_parameters = irreducible_parameters
        self._parameters = np.dot(self._irreducible_parameters,
                                  self._hyper_vectors)

    def get_irreducible_parameters(self):
        '''Return a copy of the irreducible_parameters.

        Returns
        -------
        numpy array
            current set of irreducible parameters
        '''
        return self._irreducible_parameters.copy()

    def get_parameters(self):
        '''Return a copy of the (full set of) parameters.

        Returns
        -------
        numpy array
            current set of parameters

        Todo
        ----
        Evaluate if this really is needed?
        '''
        return self._parameters.copy()

    def get_force_constants(self, atoms, format='dict', order=None):
        '''Return force constants for atoms object in different formats.

        Parameters
        ----------
        atoms : ASE-atoms
            atoms object
        format : str
            Format for force constants ('dict'|'arrays')
        order : int
            if format is arrays then only force constants of this order is
            returned. Returns all if order is None.

        Returns
        -------
        dict or arrays
            force constants
        '''
        assert format in ['dict', 'arrays']
        fcm = FCM(atoms, self._fcp)
        fcm.parameters = self._parameters
        fc_dict = fcm.get_forceconstants()
        if format == 'dict':
            if order is not None:
                print('keyword order ignored for format dict')
            return fc_dict
        elif format == 'arrays':
            if order is None:
                return fcdict_to_arrays(fc_dict)
            else:
                fc_order = {}
                for cluster, fc in fc_dict.items():
                    if len(cluster) == order:
                        fc_order[cluster] = fc
                return fcdict_to_arrays(fc_order)[order]

    def _set_scale_vector(self):
        '''Set up normalization vector used to normalize fit data.'''
        irreducible_parameter_orders = []
        data = self._fcp.get_data()
        for hv in self._hyper_vectors:
            non_zeros = np.nonzero(hv)
            i = non_zeros[0]
            for orb in data:
                if i in orb['parameter_indices']:
                    irreducible_parameter_orders.append(orb['order'])
                    break

        scale_vector = []
        for order in irreducible_parameter_orders:
            scale_vector.extend([1.0/length_scale**(order-1)])

        self._irreducible_parameter_orders = irreducible_parameter_orders
        self._scale_vector = scale_vector

    def _compute_single_cluster_matrix(self, atoms):
        displacements = atoms.get_array('displacements')
        fcm = FCM(atoms, self._fcp)
        fcm_calc = FCMCalculator(fcm)

        M = np.zeros((displacements.shape[0] * 3,
                      len(self._irreducible_parameters)))
        for i in range(len(self._irreducible_parameters)):
            irreducible_parameters = np.zeros(
                (len(self._irreducible_parameters),))
            irreducible_parameters[i] = 1.0
            self.set_irreducible_parameters(irreducible_parameters)
            parameters = self.get_parameters()
            fcm_calc.set_parameters(parameters)
            M[:, i] = fcm_calc.calc_forces(displacements).flatten()
        return M


class FitStructure:
    '''This class holds a supercell with displacements and forces as well as
    the fit matrix.

    Attributes
    ----------
    atoms : ASE Atoms object
        supercell structure
    fit_matrix : numpy array
        fit matrix; numpy array with shape[0] = 3 * len(atoms)
    '''
    def __init__(self, atoms, fit_matrix=None):
        self._fit_ready = False
        self._atoms = atoms
        self.set_fit_matrix(fit_matrix)

    @property
    def fit_matrix(self):
        '''numpy array : the fit matrix'''
        return self._fit_matrix

    @property
    def atoms(self):
        '''ASE Atoms object : supercell structure'''
        return self._atoms

    @property
    def forces(self):
        '''numpy array : forces'''
        return self._atoms.get_array('forces')

    @property
    def displacements(self):
        '''numpy array : atomic displacements'''
        return self._atoms.get_array('displacements')

    @property
    def fit_ready(self):
        '''boolean : True if the structure is prepared for fitting, i.e. the
        fit matrix is available'''
        return self._fit_ready

    def set_fit_matrix(self, fit_matrix):
        '''Set the fit matrix.

        Parameters
        ----------
        fit_matrix : numpy array
            fit matrix for this structure; numpy array with shape[0] = 3 *
            len(atoms)
        '''
        if fit_matrix is not None:
            if fit_matrix.shape[0] == len(self._atoms) * 3:
                self._fit_matrix = fit_matrix
                self._fit_ready = True
        else:
            self._fit_matrix = None

    def __len__(self):
        return len(self._atoms)


def shuffle_data(M, forces):
    '''Shuffle fit matrix (`M`) and target force vector (`forces`).

    Parameters
    ----------
    M : numpy array
        fit matrix to be shuffled
    forces : list / numpy vector
        target forces

    Returns
    -------
    tuple of two arrays
        the first array corresponds to the fit matrix and the second to the
        target forces
    '''
    row_inds = np.arange(M.shape[0])
    np.random.shuffle(row_inds)
    M = M[row_inds, :]
    forces = forces[row_inds]
    return M, forces


def read_cluster_matrix(fname):
    '''
    Todo
    ----
    Write a docstring.
    '''
    import os
    if not os.path.isfile(fname):
        raise ValueError('File not found %s' % fname)

    data_items = np.load(fname).items()
    for dat in data_items:
        if dat[0] == 'M':
            M = dat[1]
        elif dat[0] == 'forces':
            forces = dat[1]
    return M, forces


def get_hyper_vectors(constraint_matrices):
    '''
    Todo
    ----
    Write a docstring.
    '''
    hvs = {}
    for order, M in constraint_matrices.items():
        hvs[order] = []
        sol = eig(M)
        eig_vals = sol[0]
        eig_vecs = sol[1].T
        for (eig_val, eig_vec) in zip(eig_vals, eig_vecs):
            if abs(eig_val) < 1e-12:
                hvs[order].append(eig_vec)
        hvs[order] = np.array(hvs[order])
    tmp = []
    for order in sorted(hvs):
        tmp.append(hvs[order])
    return block_diag(*(hvs[order] for order in sorted(hvs)))
