import numpy as np
import itertools
from scipy.linalg import lu, eig
import numbers

def get_symmetry_matrix(cluster):
    '''Constructs a matrix representing the permutation symmetry of a cluster

    The force constant tensor indices must obey this symmetry.

    Todo
    ----
    Document this method.
    '''
    
    for i in cluster:
        assert isinstance(i, numbers.Integral)
    assert sorted(cluster) == sorted(cluster)

    # [0,0,1,3,3,3] -> [2,1,3]
    multiplicities = np.unique(cluster, return_counts=True)[1]
    order = len(cluster)

    # Transforms a multi-index to a number by interpreting it as a base-3
    # number 
    # order=3 -> bcv = [3**2, 3**1, 3**0]
    bcv = np.power(3, list(reversed(range(order))))
    def flatten(indices):
        return np.dot(indices, bcv)
    
    dim = 3**order
    M = np.zeros((dim, dim))
    # Loop over all (multi)-indices
    for multi_index in itertools.product([0, 1, 2], repeat=order):
        row = flatten(multi_index)
        # Rearange the indices to produce the lowest number when mapped
        sorted_multi_index = []
        j = 0
        for m in multiplicities:
            sorted_multi_index.extend(sorted(multi_index[j:j + m]))
            j += m
        col = flatten(sorted_multi_index)
        M[row, col] = 1
    M -= np.eye(3**order)
    return M


def symmetrize_tensor(rotations, permutations, prototype, tol=1e-12):
    """Takes eigensymmeries for a cluster and returns eigentensors

    Function symmetrizes (generates) eigentensors given eigensymmetries and a
    prototype cluster

    Parameters
    ----------
    rotations : list of ndarrays
        list of the rotation matrix belonging to each eigensymmetry.
    permutations : list of arrays
        list of permutation vectors belonging to each eigensymmetry
    prototype : list
        A list representing the atoms in the cluster. Used to deduce the
        atom label permutation symmetries

    Returns
    -------
    eigentensors : list of ndarrays
        A list of eigentensors represented as ndarrays

    Todo
    ----
    * Fix the random rounds and make them consistent.
    """

    order = len(prototype)
    dim = 3**order
    I3 = np.eye(dim)
    M = get_symmetry_matrix(prototype)

#    bcv = np.power(3, list(reversed(range(order))))
#    def flatten(indices):
#        return np.dot(indices, bcv)

    for sym, (R, perm) in enumerate(zip(rotations, permutations)):
        a = list(range(order))
        b = list(range(order, order + order))
        perm_inv = np.argsort(perm)
        tensor = []
        for o in range(order):
            tensor.append(R)
            tensor.append([b[perm_inv[o]], a[o]])
        M2 = np.einsum(*tensor)
        M2 = M2.reshape((dim, dim))
        M2 -= I3
        #for i in range(dim):
        #    norm = np.linalg.norm(M2[i,:])
        #    if norm > tol:
        #        M2[i,:] /= norm
        #    else:
        #        M2[i,:] = 0
        M = np.vstack((M, M2))
        M = lu(M)[2]
        M[np.abs(M) < tol] = 0
    print(np.unique(np.log10(np.abs(M)),return_counts=True))
    import sympy
    M = sympy.SparseMatrix(M)
    nullspace = M.nullspace()
    eig_vecs = []
    for col in nullspace:
        tmp = np.zeros(dim)
        for i, num in enumerate(col):
            tmp[i] = np.float64(num)
        eig_vecs.append(tmp)
    eig_vals = np.zeros(len(eig_vecs))
    eigen_tensors = []

#    _, eig_vals, eig_vecs = np.linalg.svd(M)
#    eig_vals = sol[0]
#    eig_vecs = sol[1].T
#    M[np.abs(M) < tol] = 0
    for (eig_val, eig_vec) in zip(eig_vals, eig_vecs):
        if abs(eig_val) < tol:
            eig_vec[np.abs(eig_vec) < tol] = 0
            eigen_tensor = eig_vec.reshape((3,)*order)
#            eigen_tensor = np.zeros((3,) * order)
#            for a in itertools.product([0, 1, 2], repeat=order):
#                i = flatten(a)
#                eigen_tensor[a] = eig_vec[i].copy()
            eigen_tensors.append(eigen_tensor)
    #print(len(eigen_tensors))
    for et in eigen_tensors:
        #et[np.abs(et) < 1e-10] = 0
        #et[np.bitwise_and(np.abs(et) > 1-1e-10, np.abs(et) < 1+1e-10)] = 1
        et = et.round(14)
    for i,j in itertools.combinations(range(len(eigen_tensors)), 2):
        assert not np.allclose(eigen_tensors[i], eigen_tensors[j])
        assert tol > np.dot(eigen_tensors[i].flatten(),
                            eigen_tensors[j].flatten())
    if not eigen_tensors:
        eigen_tensors.append(np.zeros((3,) * order))
    return eigen_tensors
