import numpy as np
from hiphive.calculators import FCMCalculator
from hiphive import ForceConstantModel as FCM
from scipy.linalg import eig, block_diag


length_unit = 0.15  # normalization constant


class FitJob:
    """ Fitjob class



    Attributes
    -----------
    fcp: ForceConstantPotential
        Force constant potential object which serves as the basis for
        everything done in fitjob
    atoms_list: list
        list of ASE-Atoms objects
    M_list: list
        List of fit matrices for each atoms in atoms_list
    forces_list: list
        List of forces for each atoms in atoms_list


    TODO
    -----
    Fix normalization vector and apply it correctly to fit matrices

    Allow user to specify whether parameters or hyperparameters should be used

    Allow user to specify normalization length

    Make update_fit_data smart and only update if needed, for instance dont
    recompute all fit_matrices only because one new supercell was added

    """

    def __init__(self, fcp, atoms_list=[]):
        self._fcp = fcp

        self._atoms_list = []
        for atoms in atoms_list:
            self.add_atoms(atoms)

        self._M_list = []
        self._forces_list = []

        # setup hyper parameters
        constraint_matrices = fcp.get_sum_rule_constraint_matrices()
        self._hyper_vectors = get_hyper_vectors(constraint_matrices)
        self._hyperparameters = np.zeros((self._hyper_vectors.shape[0],))
        self._parameters = np.zeros((self._hyper_vectors.shape[1],))

        self._set_norm_vector()

    def _set_norm_vector(self):
        norm_vector = []
        for orbit in self._fcp.orbits:
            order = orbit.order
            norm_vector.extend([1.0/length_unit**(order-1)] * len(orbit.parameters))
        
        #assert len(norm_vector) == len(self._hyperparameters)
        #self._norm_vector = np.array(norm_vector)

    def add_supercell(self, atoms):
        if 'displacements' not in atoms.arrays.keys():
            print('Warning: Skipping atoms object, no displacements found')
            return
        if 'forces' not in atoms.arrays.keys():
            print('Warning: Skipping atoms object, no forces found')
            return
        self._atoms_list.append(atoms.copy())

    def update_fit_data(self, normalize=True):
        for atoms in self._atoms_list:
            M = self._compute_single_cluster_matrix(atoms)
            self._M_list.append(M)
            self._forces_list.append(atoms.get_array('forces').flatten())

    def get_single_fit_data(self, index):
        """ Returns fit data for single structures with index """
        return self._M_list[index], self._forces_list[index]

    def get_all_fit_data(self):
        """ Get all fit data stacked into np array  """
        return np.vstack(self._M_list), np.hstack(self._forces_list)

    def set_hyperparameters(self, hyperparameters):
        """ Updates hyperparameters aswell as parameters """
        assert hyperparameters.shape == self._hyperparameters.shape
        self._hyperparameters = hyperparameters
        self._parameters = np.dot(self._hyperparameters, self._hyper_vectors)

    def get_parameters(self):
        return self._parameters.copy()

    def _compute_single_cluster_matrix(self, atoms):
        displacements = atoms.get_array('displacements')
        fcm = FCM(atoms, self._fcp)
        fcm_calc = FCMCalculator(fcm)

        M = np.zeros((displacements.shape[0] * 3, len(self._hyperparameters)))
        for i in range(len(self._hyperparameters)):
            hyperparameters = np.zeros((len(self._hyperparameters),))
            hyperparameters[i] = 1.0
            self.set_hyperparameters(hyperparameters)
            parameters = self.get_parameters()
            fcm_calc.set_parameters(parameters)
            M[:, i] = fcm_calc.calc_forces(displacements).flatten()
        return M


def shuffle_data(M, forces):
    row_inds = np.arange(M.shape[0])
    np.random.shuffle(row_inds)
    M = M[row_inds, :]
    forces = forces[row_inds]
    return M, forces


def read_saved_cluster_matrix(fname):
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
