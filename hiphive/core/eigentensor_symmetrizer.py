import numpy as np
import itertools
from scipy.linalg import lu, eig
import numbers
from hiphive.io.logging import hiphive_logger
logger = hiphive_logger.getChild('etsym')

def _get_multiplicity_constraint(cluster):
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
    M = np.zeros((dim, dim), dtype=np.int64)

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
    M -= np.eye(3**order, dtype=np.int64)
    return M

def assert_eigentensors(eigentensors)
    for i,j in itertools.combinations(range(len(eigentensors)), 2):
        assert not np.allclose(eigentensors[i], eigentensors[j])

def _get_numpy_symmetry_constraint(perm, R):
    ''' This method will always return a matrix of the same dtype as the
    rotation matrices'''
    order = len(perm)
    dim = 3**order
    a = list(range(order))
    b = list(range(order, order + order))
    perm_inv = np.argsort(perm)
    tensor = []
    for o in range(order):
        tensor.append(R)
        tensor.append([b[perm_inv[o]], a[o]])
    M = np.einsum(*tensor)
    M = M.reshape((dim, dim))
    M -= np.eye(dim, dtype=M.dtype)
    return M


def _get_full_constraint_matrix(M, rotations, permutations, compress,
                                simplify):
    for sym, (R, perm) in enumerate(zip(rotations, permutations)):
        M_tmp = _get_numpy_symmetry_constraint(perm, R)
        # At this point M_tmp is the same type as the rotations
        M = _compress(M, M_tmp, compress, simplify)
    return M


def _compress(M, M_tmp, compress, simplify):
    if compress == 'numeric':
        return _numeric_compress(M, M_tmp)
    elif compress == 'symbolic':
        return _symbolic_compress(M, M_tmp, simplify)
    else:
        return np.vstack((M, M_tmp))

def _numeric_compress(M, M_tmp):
    M = np.vstack((M, M_tmp))
    M = lu(M)[2]
    return M


def _nsimplify(M):
    M_simplify = sympy.SparseMatrix(*M.shape, 0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            M_simplify = sympy.nsimplify(M[i,j])
    return M_simplify


def _symbolic_compress(M, M_tmp, simplify):
    if M_tmp.dtype is np.int64:
        M_tmp = sympy.SparseMatrix(M_tmp)
    elif simplify:
        M_tmp = _nsimplify(M_tmp)
    else:
        M_tmp = sympy.SparseMatrix(M_tmp)
    M = sympy.SparseMatrix.vstack(M, M_tmp)
    M = sympy.Matrix.rref(M)[0]
    return M


def _get_eigentensors(M, mode, simplify)

    order = len(M.shape[1]) // 3
    if mode == 'symbolic':
        M = sympy.SparseMatrix(M)
        if simplify:
            M = _nsimplify(M)
        nullspace = M.nullspace()
        eigvecs = []
        for col in nullspace:
            tmp = np.zeros(dim)
            for i, num in enumerate(col):
                tmp[i] = np.float64(num)
            eigvecs.append(tmp)
        eigvals = np.zeros(len(eigvecs))
    elif mode == 'numeric':
        M_tmp = np.zeros(M.shape)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                M_tmp[i,j] = np.loat64(M[i,j])
        _, eigvals, eigvecs = np.linalg.svd(M_tmp)
    eigentensors = []
    for (eigval, eigvec) in zip(eigvals, eigvecs):
        if abs(eigval) < tol:
            eigentensor = eigvec.reshape((3,)*order)
            eigentensors.append(eigentensor)
    integer_eigentensors = True
    for et in eigentensors:
        if not np.allclose(et, et.round(0)):
            integer_eigentensors = False
    if integer_eigentensors:
        for i, et in enumerate(eigentensors):
            eigentensors[i] = np.int64(et.round(0))
    return eigentensors

def symmetrize_tensor(rotations, permutations, prototype):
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

    ''' For each symmetry, the constraint matrix can be reduced to square
    again. This can be done either by 'symbolic', 'numeric' or not at all
    (None). Default is None since the matrix is often small enough to fit
    in memory.
    '''
    compress_mode = None

    '''This is the tolerance used when the rotation matrices are checked if
    they are integers
    '''
    integer_rotation_tolerance = 1e-12

    '''If this is True before every symbolic compression the values will be
    simplified by sympy, potentially turning them into exact rational or 
    irrational numbers. This can be useful for systems with non-integer
    rotation matrices in cartesian coordinates e.g. hcp. The main purpose is
    to make the rref more stable against repeating rounding errors.
    '''
    simplify_before_compress = False
    
    simplify_before_last_compress = False

    '''If the compress_mode is None the constraint matrix might be compressed
    right before the nullspace() solver
    '''
    compress_before_solve = 'numeric'

    '''This might make the nullspace() more stable
    '''
    simplify_before_solve = True

    solve_mode = 'symbolic'

    if compress_mode == 'symbolic' or solve_mode == 'symbolic':
        import sympy

    # Check if the given rotations are close to integer matrices. If they are
    # make them explicit numpy integer matrices.
    max_diff = 0.0
    for R in rotations:
        max_diff = max(np.max(np.abs(R - R.round(0))), max_diff)
    integer_rotations = max_diff < integer_rotation_tolerance
    if integer_rotations:
        logger.debug('Rotations close to int, changing type')
        rotations = [R.round(0).astype(np.int64) for R in rotations]
        simplify_before_compress = False
    else:
        logger.debug('Rotations not close to integer, ' +
                     'max diff:{}, tol:{}'
                     .format(max_diff, tol))

    # This is an int matrix by default
    M = _get_symmetry_matrix(prototype)

    if compress_mode == 'symbolic':
        M = sympy.SparseMatrix(M)

    constraint_matrix = \
            _get_full_constraint_matrix(M, rotations, permutations,
                                        compress_mode,
                                        simplify_before_compress)

    eigentensors = _get_eigentensors(constraint_matrix, solve_mode,
                                     simplify_before_solve)
    
    assert_eigentensors(eigentensors)
    
    return eigentensors


