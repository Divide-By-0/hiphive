import numpy as np
import pickle
from scipy.linalg import eig, block_diag

from hiphive.core.force_constant_model import ForceConstantModel as FCM
from hiphive.calculators import FCMCalculator

from hiphive.core.utilities import fcdict_to_arrays
from hiphive.trainstation.fit_methods import (fit_least_squares, fit_lasso,
                                              fit_bayesian_ridge, fit_ardr)
from hiphive.trainstation.tools import compute_errors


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
    * Allow user to specify normalization length
    '''

    def __init__(self, fcp, atoms_list=[]):
        self._fcp = fcp

        # setup irreducible parameters
        constraint_matrices = fcp.get_sum_rule_constraint_matrices()
        self._hyper_vectors = get_hyper_vectors(constraint_matrices)
        self._irreducible_parameters = np.zeros((
            self._hyper_vectors.shape[0],))
        self._parameters = np.zeros((self._hyper_vectors.shape[1],))

        # Setup normalization
        self._set_scale_vector()

        # Add atomic structures
        self._structure_list = []
        for atoms in atoms_list:
            self.add_structure(atoms)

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

    def add_structure(self, atoms, user_tag='', compute_fit_matrix=True):
        '''Add a structure to the training set.

        Parameters
        ----------
        atoms : ASE Atoms object
            the structure to be added; the Atoms object must contain
            supplementary per-atom arrays with displacements and forces
        user_tag : str
            custom user tag to identify structure
        compute_fit_matrix : bool
            if True, fit_matrix is computed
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
        structure = FitStructure(atoms_copy, user_tag)

        if compute_fit_matrix:
            M = self._compute_single_cluster_matrix(structure.atoms)
            structure.set_fit_matrix(M)

        self._structure_list.append(structure)

    def update_fit_data(self):
        '''Update the fit (`M`) matrices'''
        for structure in self._structure_list:
            if not structure.fit_ready:
                M = self._compute_single_cluster_matrix(structure.atoms)
                structure.set_fit_matrix(M)

    def get_orbit_data(self):
        ''' Get useful data for each orbit

        Returns
        -------
        list
            a list of dictionaries, each of which represents one orbit and
            contains compact information about the orbit
        '''
        return self._fcp.get_data()

    def get_fit_data(self, structures=None):
        '''Return fit data for all structures. The sampling matrices (`M`) and
        target forces for all structures are stacked into numpy arrays.

        Parameters
        ----------
        structures: list, tuple, int
            list of integers corresponding to structure indicies. Defaults to
            None and in that case returns all fit data available.

        Returns
        -------
        numpy array, numpy array
            sampling (cluster) matrices and target forces for all structures
            stacked into single arrays, respectively
        '''
        if structures is None:
            M_list = [s.fit_matrix
                      for s in self._structure_list if s.fit_ready]
            f_list = [s.forces.flatten()
                      for s in self._structure_list if s.fit_ready]
        else:
            M_list, f_list = [], []
            for i in structures:
                if not self._structure_list[i].fit_ready:
                    raise ValueError('Structure {} is not fit ready'.format(i))
                M_list.append(self._structure_list[i].fit_matrix)
                f_list.append(self._structure_list[i].forces.flatten())

        if len(M_list) == 0:
            print('Warning: No available fit data for {}'.format(structures))
            return np.array([]), np.array([])
        return np.vstack(M_list), np.hstack(f_list)

    def train(self, method='least-squares',
              training_structures=None, training_fraction=None,
              validation_structures=None, validation_fraction=None,
              seed=None, update_parameters=True):
        '''Train irreducible parameters using available data.

        Parameters
        ----------
        method : string
            method to be used for training; options include 'least-squares',
            'brr' (Bayesian ridge regression), 'arr' (automatic relevance
            determination regression), and 'lasso' (least absolute shrinkage
            and selection operator)
        training_structures : list, tuple, array
            indices of structures to be included in training set
        training_fraction : float
            fraction of training data (target force components) that will be
            used for training
        validation_structures : list, tuple, array
            indices of structures to be included in validation set
        validation_fraction : float
            fraction of validation data (target force components) that will be
            used for validation
        seed : int
            seed for random number generator; `None`=do not (re-)initialize
        update_parameters : boolean
            set this parameter to False in order to prevent overwriting the
            parameters that are currently stored in the `HiPhive` object.

        Returns
        -------
        dict
            info dictionary with all fit info
        '''

        info = {}

        # Split training and validation sets
        available_structures = np.array([i for i,
                                        s in enumerate(self._structure_list)
                                        if s.fit_ready])
        N = len(available_structures)
        if N == 0:
            raise ValueError('No available fit data')

        if training_structures is None and validation_structures is None:
            Nsplit = np.round(0.7 * N).astype(int)
            training_structures = available_structures[range(Nsplit)]
            validation_structures = available_structures[range(Nsplit, N)]
        elif training_structures is None:
            training_structures = [i for i in range(N)
                                   if i not in validation_structures]
        elif validation_structures is None:
            validation_structures = [i for i in range(N)
                                     if i not in training_structures]

        M_training, f_training = self.get_fit_data(training_structures)
        M_validation, f_validation = self.get_fit_data(validation_structures)
        info['training_structures'] = training_structures
        info['validation_structures'] = validation_structures

        if seed is not None:
            assert isinstance(seed, int), 'seed must be int'
            np.random.seed(seed)

        training_set = None
        if training_fraction is not None:
            assert isinstance(training_fraction, float), \
                'training_fraction must be float'
            nset = int(training_fraction * len(M_training))
            training_set = sorted(np.random.choice(range(0, len(M_training)),
                                                   nset, replace=False))
            M_training = M_training[training_set]
            f_training = f_training[training_set]
            info['training-set'] = training_set

        validation_set = None
        if validation_fraction is not None:
            assert isinstance(validation_fraction, float), \
                'validation_fraction must be float'
            nset = int(validation_fraction * len(M_validation))
            validation_set = sorted(np.random.choice(range(0,
                                                           len(M_validation)),
                                                     nset, replace=False))
            M_validation = M_validation[validation_set]
            f_validation = f_validation[validation_set]
            info['validation-set'] = validation_set

        # perform fit
        if method == 'least-squares':
            irr_params = fit_least_squares(M_training, f_training)
        elif method == 'brr':
            irr_params = fit_bayesian_ridge(M_training, f_training)
        elif method == 'lasso':
            irr_params = fit_lasso(M_training, f_training)
        elif method == 'ardr':
            irr_params = fit_ardr(M_training, f_training)
        else:
            raise Exception('Unknown optimization algorithm.')
        info['optimization-method'] = method
        info['params'] = irr_params

        # compute and print errors
        info['training-MAE'], info['training-RMSE'] = \
            compute_errors(M_training, irr_params, f_training)
        info['validation-MAE'], info['validation-RMSE'] = \
            compute_errors(M_validation, irr_params, f_validation)

        # Todo, add this to logger
        print('------------Optimization--------------')
        print('{:22} : {} ({})'.format('Training structures',
                                       training_structures,
                                       training_fraction))
        print('{:22} : {} ({})'.format('Validation structures',
                                       validation_structures,
                                       validation_fraction))
        print('Optimization with {}'.format(method))
        print('Training   | MAE {:8.4} eV/A'.format(info['training-MAE']))
        print('Validation | MAE {:8.4} eV/A'.format(info['validation-MAE']))
        print('-----------------Done-----------------')

        if update_parameters:
            self.set_irreducible_parameters(irr_params)
        return info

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
        self._irreducible_parameters = np.multiply(irreducible_parameters,
                                                   self._scale_vector)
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

    def print_orbit_data(self):
        '''Print basic information concerning the orbits of the force constant
        potential.'''
        orbit_data = self.get_orbit_data()
        for orbit in sorted(orbit_data, key=lambda k: (k['order'], k['size'])):
            print('  order: {}'.format(orbit['order']), end='')
            print('  size: {:.3f}'.format(orbit['size']), end='')
            print('  prototype: {:}'.format(orbit['prototype']), end='')
            print('  fc_norm: {:}'.format(np.linalg.norm(orbit['fc'])), end='')
            print('')

    def print_structures(self):
        ''' Print basic information about each structure in structure list '''
        print('------------------------Structure List------------------------')
        print('Structure index |   usertag   | N_atoms | fit_ready | average '
              'disp | average force')
        for i, structure in enumerate(self._structure_list):
            print('{:^13}'.format(i), end='')
            print('{:^20}'.format(structure.user_tag), end='')
            print('{:^5}'.format(len(structure)), end='')
            print('{:^15}'.format(str(structure.fit_ready)), end='')
            print('{:^15.4f}'.format(np.mean(np.abs(structure.displacements))),
                  end='')
            print('{:^15.4f}'.format(np.mean(np.abs(structure.forces))),
                  end='')
            print('')

    def _set_scale_vector(self):
        '''Set up normalization vector used to normalize fit data.'''
        irreducible_parameter_orders = []
        data = self._fcp.get_data()
        for hv in self._hyper_vectors:
            non_zeros = np.nonzero(hv)
            i = non_zeros[0][0]
            for orb in data:
                if i in orb['parameter indices']:
                    irreducible_parameter_orders.append(orb['order'])
                    break

        scale_vector = []
        for order in irreducible_parameter_orders:
            scale_vector.extend([1.0/length_scale**(order-1)])

        self._irreducible_parameter_orders = irreducible_parameter_orders
        self._scale_vector = np.array(scale_vector)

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
    user_tag : str
        custom user tag
    fit_matrix : numpy array
        fit matrix; numpy array with `shape[0] = 3 * len(atoms)`
    '''
    def __init__(self, atoms, user_tag='', fit_matrix=None):
        self._fit_ready = False
        self._atoms = atoms
        self._user_tag = user_tag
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

    @property
    def user_tag(self):
        return self._user_tag

    def set_fit_matrix(self, fit_matrix):
        '''Set the fit matrix.

        Parameters
        ----------
        fit_matrix : numpy array
            fit matrix for this structure; numpy array with `shape[0] = 3 *
            len(atoms)`
        '''
        if fit_matrix is not None:
            if fit_matrix.shape[0] == len(self._atoms) * 3:
                self._fit_matrix = fit_matrix
                self._fit_ready = True
        else:
            self._fit_matrix = None

    def __len__(self):
        return len(self._atoms)


def get_hyper_vectors(constraint_matrices):
    '''
    Todo
    ----
    Add docstring.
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
