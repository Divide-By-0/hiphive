import numpy as np
import itertools
from scipy.linalg import lu, eig
import numbers
from hiphive.io.logging import hiphive_logger
logger = hiphive_logger.getChild('etsym')

def _get_symmetry_matrix(cluster):
    '''Constructs a matrix representing the permutation symmetry of a cluster

    The force constant tensor indices must obey this symmetry. The idea is very
    simple. Assume the cluster is [0,1,1] and we live in 2D. This means that a
    force constant multi-index looks something like [z,x,y] or [y,y,x]. The 
    symmetry in the last two indices of the cluster means that e.g. [x,y,z] is
    equal to [x,z,y] since the two last can be freely interchanged. By mapping
    every milti-index to a unique integer a matrix can be constructed that
    encodes that the two multi-indices must be equal. E.g. [x,y,z] can be
    represented by a trinary number [0,1,2] which can be mapped do decimal 5.
    In the same manner [x,z,y] <=> [0,2,1] is mapped to 7. This constraint is
    represented by a eigen-problem Ma=a where a is an allowed flat eigentensor
    and row number 7 is zero except for column 5 which is 1 M[7,5].
    '''
    

    # First assert that the cluster is sorted and consists of int types.
    for i in cluster:
        assert isinstance(i, numbers.Integral), 'cluster should have ints!'
    assert sorted(cluster) == list(cluster), 'cluster is not sorted!'

    # Find the multiplicities of each atom
    # E.g. [0,0,1,3,3,3] -> [2,1,3]
    multiplicities = np.unique(cluster, return_counts=True)[1]

    order = len(cluster)

    # Transforms a multi-index to a number by interpreting it in base-3
    # order=3 -> bcv = [3**2, 3**1, 3**0]
    # E.g. flatten([0,2,1]) = 0*9+2*3+1*1=7
    bcv = np.power(3, list(reversed(range(order))))
    def flatten(indices):
        return np.dot(indices, bcv)
    
    # This is the number of elements in the force constant and the resulting
    # constrait matrix maps multi-indices to sorted equivalent 
    dim = 3**order
    M = np.zeros((dim, dim), dtype=int)

    # Loop over all (multi)-indices
    for multi_index in itertools.product([0, 1, 2], repeat=order):
        # Map it to its integer repr
        row = flatten(multi_index)
        # Rearange the indices to produce the lowest number when mapped
        sorted_multi_index = []
        j = 0
        for m in multiplicities:
            sorted_multi_index.extend(sorted(multi_index[j:j + m]))
            j += m
        col = flatten(sorted_multi_index)
        M[row, col] = 1
    # Remove the diagonal to produce a homogeneous system
    M -= np.eye(3**order, dtype=int)
    return M


def symmetrize_tensor(rotations, permutations, prototype, symbolic=True,
                      tol=1e-12):
    """Takes eigensymmeries for a cluster and returns eigentensors

    Function symmetrizes (generates) eigentensors given eigensymmetries and a
    prototype cluster, 

    Parameters
    ----------
    rotations : list of ndarrays
        list of the cartesian rotation matrices belonging to each
        eigensymmetry.
    permutations : list of arrays
        list of permutation vectors belonging to each eigensymmetry
    prototype : list of integers
        A list representing the atoms in the cluster. Used to deduce the
        atom label permutation symmetries. Must be sorted and integer
    symbolic : bool
        If True use sympy to find the nullspace. Slow but less prone to numeric
        issues.

    Returns
    -------
    eigentensors : list of ndarrays
        A list of eigentensors represented as ndarrays
    """

    if symbolic:
        logger.debug('Using symbolic mode for eigentensors')
        import sympy

    # Check if the given rotations are close to integer matrices. If they are
    # make them explicit numpy integer matrices.
    max_diff = 0.0
    for R in rotations:
        max_diff = max(np.max(np.abs(R - R.round(0))), max_diff)

    integer_rotations = np.isclose(max_diff, 0)

    if not integer_rotations:
        logger.warning('Rotations not close to integer, ' +
                       'max diff:{}, tol:{}'
                       .format(max_diff, tol))
    elif integer_rotations:
        logger.debug('Rotations close to int, changing type to int64')
        rotations = [R.round(0).astype(int) for R in rotations]

    order = len(prototype)
    dim = 3**order
    # This is an np.int64 by default
    M = _get_symmetry_matrix(prototype)
    # It will be used with the einsumed rotations so it must be the same type
    dtype = np.int64 if integer_rotations else np.float64
    M = M.astype(dtype)
    I3 = np.eye(dim, dtype=dtype)

    if symbolic:
        M_sympy = sympy.SparseMatrix.zeros(dim)
        for i, j in itertools.product(range(dim), repeat=2):
            M_sympy[i,j] = sympy.nsimplify(M[i,j])
        M = M_sympy

    bcv = np.power(3, list(reversed(range(order))))
    def flatten(indices):
        return np.dot(indices, bcv)

    for sym, (R, perm) in enumerate(zip(rotations, permutations)):
        a = list(range(order))
        b = list(range(order, order + order))
        perm_inv = np.argsort(perm)
        tensor = []
        for o in range(order):
            tensor.append(R)
            tensor.append([b[perm_inv[o]], a[o]])
        M_tmp = np.einsum(*tensor)
        M_tmp = M_tmp.reshape((dim, dim))
        M_tmp -= I3
        if symbolic:
            if integer_rotations:
                M_tmp = sympy.SparseMatrix(M_tmp)
            else:
                M_sympy = sympy.SparseMatrix.zeros(dim)
                for i, j in itertools.product(range(dim), repeat=2):
                    M_sympy[i,j] = sympy.nsimplify(M_tmp[i,j])
                M_tmp = M_sympy
            M = sympy.SparseMatrix.vstack(M, M_tmp)
            M = sympy.Matrix.rref(M)[0]
        else:
            M = np.vstack((M, M_tmp))
            M = lu(M)[2]
    if symbolic:
        nullspace = M.nullspace()
        eigvecs = []
        for col in nullspace:
            tmp = np.zeros(dim)
            for i, num in enumerate(col):
                tmp[i] = np.float64(num)
            eigvecs.append(tmp)
        eigvals = np.zeros(len(eigvecs))
    else:
        _, eigvals, eigvecs = np.linalg.svd(M)
        eigvals = sol[0]
        eigvecs = sol[1].T
    eigentensors = []
    floor_log_abs = np.floor(np.log10(np.abs(eigvals)[np.abs(eigvals)>0]))
    tmp = np.unique(floor_log_abs, return_counts=True)[1]
    logger.debug('Tol: {}, Larger eigenvalues: {}'.format(tol, tmp))
    for (eigval, eigvec) in zip(eigvals, eigvecs):
        if abs(eigval) < tol:
            eigentensor = eigvec.reshape((3,)*order)
            eigentensors.append(eigentensor)
    integer_eigentensors = True
    for i in range(len(eigentensors)):
        et = eigentensors[i]
        if not np.allclose(et, et.round(0)):
            integer_eigentensors = False
    if integer_eigentensors:
        for i, et in enumerate(eigentensors):
            eigentensors[i] = np.int64(et.round(0))
    for i,j in itertools.combinations(range(len(eigentensors)), 2):
        assert not np.allclose(eigentensors[i], eigentensors[j])
    return eigentensors
