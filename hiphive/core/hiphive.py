"""
Core class

"""


import numpy as np
from scipy.linalg import eig, block_diag


from hiphive.core.force_constant_model import ForceConstantModel as FCM
from hiphive.calculators import FCMCalculator

from hiphive.core.utilities import fcdict_to_arrays
from hiphive.fitting.fit_methods import fit_L2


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

        # setup hyper parameters
        constraint_matrices = fcp.get_sum_rule_constraint_matrices()
        self._hyper_vectors = get_hyper_vectors(constraint_matrices)
        self._irreducible_parameters = np.zeros((self._hyper_vectors.shape[0],))
        self._parameters = np.zeros((self._hyper_vectors.shape[1],))

        # self._set_scale_vector()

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
        '''Update the sampling (fit) matrices

        Parameters
        ----------

        Todo
        ----
        * Check description and docstring.
        '''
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
        f_list = [s.forces.flatten() for s in self._structure_list if s.fit_ready]

        if len(M_list) == 0:
            print('No fit data available')
            return None, None
        return np.vstack(M_list), np.hstack(f_list)

    def train(self, update_parameters=True):
        ''' Train hyperparameters using available data '''
        irr_params = fit_L2(*self.get_fit_data())

        if update_parameters:
            self.set_irreducible_parameters(irr_params)

    def set_irreducible_parameters(self, irreducible_parameters):
        '''Update hyper parameters as well as parameters.

        Parameters
        ----------
        irreducible_parameters : numpy array
            set of hyper parameters

        Todo
        ----
        * Should there also be a `get_irreducible_parameters` method or
          possibly property getter/setters?
        * Check description and docstring.
        '''
        assert irreducible_parameters.shape == self._irreducible_parameters.shape
        self._irreducible_parameters = irreducible_parameters
        self._parameters = np.dot(self._irreducible_parameters,
                                  self._hyper_vectors)

    def get_parameters(self):
        '''Return a copy of the parameters.

        Returns
        -------
        numpy array
            current set of parameters

        Todo
        ----
        * One could/should also (instead) expose the parameters via a getter
          (without a getter) property
        '''
        return self._parameters.copy()

    def get_force_constants(self, atoms, format='dict'):
        ''' Return forceconstants for atoms object in specified format

        Parameters
        ----------
        atoms : ASE-atoms
            atoms object
        format : str
            Format for forceconstants (dict, arrays), default is dict

        Returns
        -------
        fc_dict
            fc_dict in either dict or arrays format
        '''
        assert format in ['dict', 'arrays']
        fcm = FCM(atoms, self._fcp)
        fcm.parameters = self._parameters
        fc_dict = fcm.get_forceconstants()
        if format == 'dict':
            return fc_dict
        elif format == 'arrays':
            return fcdict_to_arrays(fc_dict)

    def _set_scale_vector(self):
        ''' Setup normalization vector used to normalize fit data '''
        hyperparameter_orders = []
        data = self._fcp.get_data()
        for hv in self._hyper_vectors:
            non_zeros = np.nonzero(hv)
            i = non_zeros[0]
            for orb in data:
                if i in orb['parameter_indices']:
                    hyperparameter_orders.append(orb['order'])
                    break

        scale_vector = []
        for order in hyperparameter_orders:
            scale_vector.extend([1.0/length_scale**(order-1)])

        self._hyperparameter_orders = hyperparameter_orders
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
    ''' Structure class which holds a supercell with displacements and forces
    aswell as the fit_matrix.

    Attributes
    ----------
    atoms : ASE-atoms
        ase atoms object
    fit_matrix : array
        numpy array with shape[0] = len(atoms)

    '''
    def __init__(self, atoms, fit_matrix=None):
        self._fit_ready = False
        self._atoms = atoms
        self.set_fit_matrix(fit_matrix)

    @property
    def fit_matrix(self):
        return self._fit_matrix

    @property
    def atoms(self):
        return self._atoms

    @property
    def forces(self):
        return self._atoms.get_array('forces')

    @property
    def displacements(self):
        return self._atoms.get_array('displacements')

    @property
    def fit_ready(self):
        return self._fit_ready

    def set_fit_matrix(self, fit_matrix):
        if fit_matrix is not None:
            if fit_matrix.shape[0] == len(self._atoms) * 3:
                self._fit_matrix = fit_matrix
                self._fit_ready = True
        else:
            self._fit_matrix = None

    def __len__(self):
        return len(self._atoms)


def shuffle_data(M, forces):
    '''
    Todo
    ----
    Write a docstring.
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
