import numpy as np
from fcm.force_constant_model import ForceConstantModel as FCM
from scipy.linalg import eig, block_diag

length_unit = 0.20  # normalization constant


class FitJob:

    def __init__(self, fcp, atoms_list=[]):
        self._fcp = fcp

        self._M_list = []
        self._forces_list = []

        self._atoms_list = []
        for atoms in atoms_list:
            self.add_atoms(atoms)

    def add_atoms(self, atoms):
        if 'displacements' not in atoms.arrays.keys():
            print('Warning: Skipping atoms object, no displacements found')
            return
        if 'forces' not in atoms.arrays.keys():
            print('Warning: Skipping atoms object, no forces found')
            return
        self._atoms_list.append(atoms.copy())

    def setup_fit_data(self, normalize=True):
        for atoms in self._atoms_list:
            fcm = FCM(atoms, self._fcp)
            M = compute_cluster_matrix(fcm, atoms.get_array('displacements'))
            self._M_list.append(M)
            self._forces_list.append(atoms.get_array('forces').flatten())

    def get_fit_data(self):
        return np.vstack(self._M_list), np.hstack(self._forces_list)


def compute_cluster_matrix(fcm, displacements):
    M = np.zeros((displacements.shape[0] * 3, len(fcm.hyperparameters)))
    for i in range(len(fcm.hyperparameters)):
        hyperparameters = np.zeros((len(fcm.hyperparameters),))
        hyperparameters[i] = 1.0
        fcm.hyperparameters = hyperparameters
        M[:, i] = fcm.calc_forces(displacements).flatten()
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
                
