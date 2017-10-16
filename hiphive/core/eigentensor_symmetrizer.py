import numpy as np
import itertools
from scipy.linalg import lu, eig


def get_symmetry_matrix(cluster):
    '''
    Todo
    ----
    Document this method.
    '''
    ms = np.unique(cluster, return_counts=True)[1].tolist()
    order = len(cluster)
    bcv = np.power(3, list(reversed(range(order))))

    def flatten(indices):
        return np.dot(indices, bcv)

    M = np.zeros((3**order, 3**order))
    for tup in itertools.product([0, 1, 2], repeat=order):
        i = flatten(tup)
        new_tup = []
        j = 0
        for m in ms:
            new_tup.extend(sorted(tup[j:j + m]))
            j += m
        j = flatten(new_tup)
        M[i, j] = 1
    M -= np.eye(3**order)
    return M


def symmetrize_tensor(rotations, permutations, cell, prototype):
    """
    Function symmetrizes (generates) eigentensors given eigensymmetries and a
    prototype cluster

    Todo
    ----
    * Document this method.
    * Fix the random rounds and make them consistent.
    """

    order = len(prototype)
    M = np.zeros((2 * 3 ** order, 3 ** order))
    M[0:3 ** order, :] = get_symmetry_matrix(prototype)
    cell = np.array(cell)
    bcv = np.power(3, list(reversed(range(order))))

    def flatten(indices):
        return np.dot(indices, bcv)

    for sym, (rot, perm) in enumerate(zip(rotations, permutations)):
        sM = np.ones((3 ** order, 3 ** order))
        R = np.linalg.inv(np.dot(np.dot(cell.T, rot), np.linalg.inv(cell.T)))
        a = list(range(order))
        b = list(range(order, order + order))
        tensor = []
        for o in range(order):
            tensor.append(R)
            tensor.append([b[perm[o]], a[o]])
        sM = np.einsum(*tensor)
        sM = sM.reshape((3 ** order, 3 ** order))
        M[1 * 3 ** order:, :] = (sM - np.eye(3**order))
        _, u = lu(M.round(12), permute_l=True)
        M[0:3 ** order, :] = u
    eigen_tensors = []
    sol = eig(u)
    eig_vals = sol[0]
    eig_vecs = sol[1].T
    for (eig_val, eig_vec) in zip(eig_vals, eig_vecs):
        if abs(eig_val) < 1e-12:
            eig_vec = eig_vec.round(4)
            eigen_tensor = np.zeros((3,) * order)
            for a in itertools.product([0, 1, 2], repeat=order):
                i = flatten(a)
                eigen_tensor[a] = eig_vec[i].copy()
            eigen_tensors.append(eigen_tensor)
    if not eigen_tensors:
        eigen_tensors.append(np.zeros((3,) * order))
    return eigen_tensors
