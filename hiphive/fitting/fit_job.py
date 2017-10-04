import numpy as np
from hiphive.calculators import FCMCalculator
from hiphive import ForceConstantModel as FCM
from scipy.linalg import eig, block_diag


length_unit = 0.15
'''float : normalization constant'''


class FitJob:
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
    '''

    def __init__(self, fcp, atoms_list=[]):
        self._fcp = fcp

        self._atoms_list = []
        for atoms in atoms_list:
            self.add_structure(atoms)

        self._M_list = []
        self._forces_list = []

        # setup hyper parameters
        constraint_matrices = fcp.get_sum_rule_constraint_matrices()
        self._hyper_vectors = get_hyper_vectors(constraint_matrices)
        self._irreducible_parameters = np.zeros((self._hyper_vectors.shape[0],))
        self._parameters = np.zeros((self._hyper_vectors.shape[1],))

        self._set_norm_vector()

    def _set_norm_vector(self):
        norm_vector = []
        for orbit in self._fcp.orbits:
            order = orbit.order
            norm_vector.extend([1.0/length_unit**(order-1)]
                               * len(orbit.parameters))

        #assert len(norm_vector) == len(self._irreducible_parameters)
        #self._norm_vector = np.array(norm_vector)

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

        self._atoms_list.append(atoms_copy)

    def update_fit_data(self, normalize=True):
        '''Update the sampling (cluster) matrices (`M`) as well as the
        target forces.

        Parameters
        ----------
        normalize : bool
            xxxx (see todo)

        Todo
        ----
        * Make this function smart and only update if needed, for instance do
          not recompute all fit matrices only because one new structure was
          added
        * the `normalize` parameter is unused.
        * Check description and docstring.
        '''
        for atoms in self._atoms_list:
            M = self._compute_single_cluster_matrix(atoms)
            self._M_list.append(M)
            self._forces_list.append(atoms.get_array('forces').flatten())

    def get_single_fit_data(self, index):
        '''Return sampling (cluster) matrix and target forces for a single
        structure.

        Parameters
        ----------
        index : int
            index of the training set structure, for which to retrieve the
            sampling matrix (`M`) and the target forces

        Returns
        -------
        numpy array, list
            sampling (cluster) matrix and target forces

        Todo
        ----
        * Check description and docstring.
        '''
        return self._M_list[index], self._forces_list[index]

    def get_all_fit_data(self):
        '''Return fit data for all structures. The sampling matrices (`M`) and
        target forces for all structures are stacked into numpy arrays.


        Returns
        -------
        numpy array, numpy array
            sampling (cluster) matrices and target forces for all structures
            stacked into single arrays, respectively
        '''
        return np.vstack(self._M_list), np.hstack(self._forces_list)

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
