"""
The ``eigentensor_symmetrizer`` module contains the main function and helper
functions for calculating the eigentensors of a force constant given the
eigensymmetries. The main function is called symmetrize_tensor.
"""

import numpy as np
import itertools
# from scipy.linalg import lu  # Used for the numeric compression
from hiphive.io.logging import logger
from hiphive.core.utilities import rotate_tensor
from hiphive.core.core_config import core_config

config = core_config.eigensymmetries

try:
    import sympy
    logger.debug('Sympy present.')
except ImportError:
    # TODO: This is now only a warning but should be handled better. The
    # default core_config assumes sympy exist.
    logger.warning('Sympy not present! Check core config!')

# TODO: give better name
logger = logger.getChild('eigensymmetries')  # This is the module logger


def symmetrize_tensor(rotations, permutations, prototype):
    # TODO: Sane check inputs?
    """Takes eigensymmeries for a cluster and returns eigentensors.

    # TODO: Write short description and fix thesis so it can be used as ref

    Parameters
    ----------
    rotations : list of 3x3 numpy ndarrays
        list of the cartesian rotation matrices belonging to each
        eigensymmetry.
    permutations : list of arrays
        list of permutation vectors belonging to each eigensymmetry
    prototype : list of integers
        A list representing the atoms in the cluster. Used to deduce the
        atom label permutation symmetries. Must be sorted and integer.

    TODO
    ----
    Reference the thesis

    Returns
    -------
    eigentensors : list of ndarrays
        A list of eigentensors represented as ndarrays
    """

    logger.debug('Symmetrizing tensor')

    # If the rotation matrices are integer matrices, change type to int

    rotations = _prepare_rotations(rotations)
    # TODO: Should the rotation matrices be double checked here?

    method = config.method
    args = (rotations, permutations, prototype)
    if method == 'iterative':
        return iterative_symmetrization(*args)
#    elif method == 'normal':
#        return normal_symmetrization(*args)


def _prepare_rotations(rotations):
    # TODO: More docstrings?
    # TODO: Sane check input? rotations not empty etc.
    """Checks if the rotations are close to integer matrices and if so changes
    type to int
    """
    # The maximum element diff between the rotation and the nearest integer
    # matrix
    max_diff = 0.0
    logger.debug('Preparing rotations')
    for R in rotations:
        R_diff = R - R.round(0)
        max_diff_tmp = np.max(np.abs(R_diff))
        max_diff = max(max_diff_tmp, max_diff)
    integer_rotations = max_diff < config.rotation_integer_tolerance
    if integer_rotations:
        logger.debug('Rotations close to int, changing type. Diff:{}. Tol:{}'
                     .format(max_diff, config.rotation_integer_tolerance))
        rotations = [R.round(0).astype(np.int64) for R in rotations]
    else:
        logger.debug('Rotations not close to integer, ' +
                     'Diff:{}, Tol:{}'
                     .format(max_diff, config.rotation_integer_tolerance))
        assert all(R.dtype == np.float64 for R in rotations)
    return rotations


def iterative_symmetrization(rotations, permutations, prototype):
    ets = init_ets_from_label_symmetry(prototype)
    if not config.crystal_symmetries:
        return ets
    for R, perm in zip(rotations, permutations):
        if np.allclose(R, np.eye(3)) and list(perm) == sorted(perm):
            continue
        ets = apply_symmetry_to_ets(ets, R, perm)
        if not ets:
            return ets
    return ets


def init_ets_from_label_symmetry(cluster):
    ets = []
    order = len(cluster)
    assert sorted(cluster) == list(cluster)
    multiplicities = np.unique(cluster, return_counts=True)[1]
    d = {}
    for multi_index in itertools.product([0, 1, 2], repeat=order):
        sorted_multi_index = []
        j = 0
        for m in multiplicities:
            sorted_multi_index.extend(sorted(multi_index[j:j + m]))
            j += m
        sorted_multi_index = tuple(sorted_multi_index)
        if sorted_multi_index not in d:
            d[sorted_multi_index] = np.zeros([3]*order, dtype=np.int64)
        d[sorted_multi_index][multi_index] = 1
    for et in d.values():
        ets.append(et)
    return ets


def apply_symmetry_to_ets(ets, R, p):

    conf = config.iterative
    dim = 3**len(ets[0].shape)
    if ets[0].dtype == np.float64 or R.dtype == np.float64:
        dtype = np.float64
    else:
        dtype = np.int64
    M = np.zeros((dim, len(ets)), dtype=dtype)

    for i, et in enumerate(ets):
        tmp = rotate_tensor(et, R.T).transpose(p)
        tmp = et - tmp
        M[:, i] = tmp.flatten()

    M[np.abs(M) < conf.zero_tolerance] = 0

    M_sym = sympy.SparseMatrix.zeros(*M.shape)

    if conf.simplify:
        if dtype is np.float64:
            tol = conf.simplify_tolerance
            for i, j in zip(*M.nonzero()):
                M_sym[i, j] = sympy.nsimplify(M[i, j], tolerance=tol)
        elif dtype is np.int64:
            for i, j in zip(*M.nonzero()):
                M_sym[i, j] = M[i, j]
    else:
        for i, j in zip(*M.nonzero()):
            M_sym[i, j] = M[i, j]
    if conf.method == 'symbolic':
        nullspace = M_sym.nullspace()
        new_ets = []
        for col in nullspace:
            eigvec = np.zeros(dim)
            for i, num in enumerate(col):
                eigvec[i] = np.float64(num)
            new_et = np.zeros(ets[0].shape)
            for i, et in zip(eigvec, ets):
                new_et += i * et
            new_ets.append(new_et)
    else:
        raise NotImplementedError

    integer = True
    for i, et in enumerate(new_ets):
        if not np.allclose(et - et.round(0), 0):
            integer = False
            break
    if integer:
        for i, et in enumerate(new_ets):
            new_ets[i] = et.round(0).astype(np.int64)

    return new_ets


def _nsimplify(M, tol=None):
    """ Simplifies a matrix with sympy.
    """
    # TODO: Fix tolerance handling
    # TODO: Docstrings?
    M_simplify = sympy.SparseMatrix(*M.shape, 0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            M_simplify[i, j] = sympy.nsimplify(M[i, j], tolerance=tol)
    # Returns sympy matrix ofc
    return M_simplify


'''
def normal_symmetrization(rotations, permutations, prototype, config):
    # Get the constraint matrix encoding the multiplicity symmetry
    ets = init_(prototype)
    # TODO: Should the constraint matrix be double checked?

    for R, perm in zip(rotations, permutations):
        if np.allclose(R, np.eye(3)) and list(perm) == sorted(perm):
            continue
        ets = _sym(ets, R, perm)
        if not ets:
            return ets
        continue
        # M_tmp will be the same type as the rotations
        M_tmp = _get_numpy_symmetry_constraint(perm, R)
        # Small elements might be introduced by einsum if rotations are not int
        M_tmp[np.abs(M_tmp) < integer_tolerance] = 0  # TODO: Fix conf
        # Compress (combine) the new constraint matrix with the previous
        M = _compress(M, M_tmp, compress_mode, simplify_before_compress)

    # TODO: Sane check assembled constraint matrix
    return ets

    if simplify_before_last_compress:
        M = _nsimplify(M)

    if compress_before_solve == 'symbolic':
        M = sympy.SparseMatrix.rref(M)[0]
    elif compress_before_solve == 'numeric':
        M = lu(M)[2]

    if simplify_before_solve:
        M = _nsimplify(M)

    if solve_mode == 'symbolic':
        M = sympy.SparseMatrix(M)
        eigentensors = _solve_symbolic(M)
    elif solve_mode == 'numeric':
        eigentensors = _solve_numeric(M)

    # TODO: summarize computation

    # Check so that no pair of eigentensors are equal
    for i, j in itertools.combinations(range(len(eigentensors)), 2):
        assert not np.allclose(eigentensors[i], eigentensors[j])

    # TODO: More et-checks, e.g. they solve the original constraints.

    return eigentensors

def _get_numpy_symmetry_constraint(perm, R):
    # TODO: More docstring with parameters?
    # TODO: Ref thesis
    order = len(perm)
    assert order > 1, 'The permutation must be at least two long'
    dim = 3**order
    a = list(range(order))
    b = list(range(order, order + order))
    perm_inv = np.argsort(perm)
    # TODO: einsum path
    einsum_input = []
    for i in range(order):
        einsum_input.append(R)
        einsum_input.append([b[perm_inv[i]], a[i]])
    M = np.einsum(*einsum_input)
    # TODO: Make sure the reshape is correct. Unit test?
    # reshape, reseize etc. which is the best method?
    M = M.reshape((dim, dim))
    M -= np.eye(dim, dtype=M.dtype)
    return M


def _compress(M, M_tmp, compress_mode, simplify):
    """Combines two constraint matrices into one and can also compress the
    resulting recatngular matrix by symbolic or numeric techinques
    """
    # TODO: If compress_mode is numeric the code assumes M and M_tmp are NumPy
    # arrays
    # TODO: Docstrings?
    # TODO: Should the modes be sent via the call or global config?
    # TODO: Sane check input? e.g. dims, types etc.
    if compress_mode == 'numeric':
        # If the compression is set to numeric the two constraint matrices will
        # first be stacked and then compressed by lu factorization. This will
        # probably not be very stable since the matrix is factorized by lu many
        # times
        # TODO: Fix smarter way of compressing if numeric is True
        M = np.vstack((M, M_tmp))
        M = lu(M)[2]
    elif compress_mode == 'symbolic':
        # First the matrix is cast to a sympy sparse
        # TODO: Is this neccessary?
        M_tmp = sympy.SparseMatrix(M_tmp)
        # It might also be simplified before compression
        if simplify:  # TODO: Fix mode config
            M_tmp = _nsimplify(M_tmp)
        # Stack the matrices
        M = sympy.SparseMatrix.vstack(M, M_tmp)
        # And compress with sympys row reduce echelon form algorithm
        M = sympy.Matrix.rref(M)[0]
    else:
        # This is the default and should not be to large under normal usage
        return np.vstack((M, M_tmp))



def _solve_symbolic(M):
    # TODO: Docstring?
    # TODO: Sane check input?
    eigvecs = []
    dim = M.shape[1]  # dim=3**order
    nullspace = M.nullspace()  # TODO: Time heavy funcs?
    # Each col in the nullspace is a basis vector which can be used as an
    # eigentensor
    for col in nullspace:
        # The eigvec will become an eigentensor later
        eigvec = np.zeros(dim)
        for i, num in enumerate(col):
            eigvec[i] = np.float64(num)  # np.float64 or float?
        eigvecs.append(eigvec)
    # since the symbolic solution guarantees eigenvalues which is zero we
    # construct them that way.
    eigvals = np.zeros(len(eigvecs))
    # The tolerance is arbitrary set to 1 (>0) because of the above
    eigentensors = _get_eigentensors(eigvecs, eigvals, 1)
    # TODO: Sane check result?
    return eigentensors


def _solve_numeric(M, tol=1e-10):
    # TODO: Docstring?
    # TODO: Fix tolerance
    M_tmp = np.zeros(M.shape)
    # Loop over the matrix and make sure it is an numpy obj.
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            M_tmp[i, j] = np.float64(M[i, j])  # TODO: float or np.float64
    # TODO: Sane check M_tmp?
    # Do an svd, the right eigvecs with eigval close to zero spans the
    # nullspace. Be carefull when dealing with the transpose of the right
    # eigspace.
    _, eigvals, eigvecs = np.linalg.svd(M_tmp)
    # TODO: Sane check right eigvecs so it is transposed in the right way?
    eigentensors = _get_eigentensors(eigvecs, eigvals, tol)
    # TODO: Sane check eigentensors?
    return eigentensors


def _get_eigentensors(eigvecs, eigvals, tol):
    # TODO: Docstring?
    # If no eigvecs then no eigentensors
    if len(eigvecs) == 0:  # TODO: Can this happen?
        # TODO: Is this debug neccessary?
        logger.debug('Force constant not permitted by symmetry')
        return []
    # TODO: Very ugly way to calculate the order. Should it be passed instead?
    order = int((np.log(len(eigvecs[0]))/np.log(3)).round(0))
    eigentensors = []
    for (eigval, eigvec) in zip(eigvals, eigvecs):
        # TODO: Fix tolerance
        # If the eigenvalue is smaller than tol the eigvec is a solution
        if abs(eigval) < tol:
            # Reshape the vector representation of the eigentensor to NumPy
            # array
            eigentensor = eigvec.reshape((3,) * order)
            eigentensors.append(eigentensor)
    # TODO: Sane check eigentensors here or elswhere
    return eigentensors


def _prepare_rotations(rotations, tol):
    # TODO: More docstrings?
    # TODO: Sane check input? rotations not empty etc.
    """Checks if the rotations are close to integer matrices and if so changes
    type to int
    """
    # The maximum element diff between the rotation and the nearest integer
    # matrix
    max_diff = 0.0
    logger.debug('Preparing rotations')
    for R in rotations:
        R_diff = R - R.round(0)
        max_diff_tmp = np.max(np.abs(R_diff))
        max_diff = max(max_diff_tmp, max_diff)
    # TODO: Fix tolerance
    integer_rotations = max_diff < tol
    if integer_rotations:
        logger.debug('Rotations close to int, changing type. Diff:{}. Tol:{}'
                     .format(max_diff, tol))
        # TODO: Should np.int64 or int be used?
        rotations = [R.round(0).astype(np.int64) for R in rotations]
    else:
        logger.debug('Rotations not close to integer, ' +
                     'Diff:{}, Tol:{}'
                     .format(max_diff, tol))
    return rotations


def symmetrize_tensor(rotations, permutations, prototype):
    # TODO: Sane check inputs?
    """Takes eigensymmeries for a cluster and returns eigentensors.

    Todo
    ----
    Write short description and fix thesis so it can be used as reference.

    Parameters
    ----------
    rotations : list of NumPy (3,3) arrays
        list of the cartesian rotation matrices belonging to each
        eigensymmetry.
    permutations : list of arrays
        list of permutation vectors belonging to each eigensymmetry
    prototype : list of integers
        A list representing the atoms in the cluster. Used to deduce the
        atom label permutation symmetries. Must be sorted and integer.

    Returns
    -------
    eigentensors : list of NumPy arrays
        list of eigentensors
    """

    logger.debug('Symmetrizing tensor')

    # TODO: Fix better access to configuration
    compress_mode = core_config.eigentensor_compress_mode
    integer_tolerance = core_config.integer_tolerance
    simplify_before_compress = core_config.eigentensor_simplify_before_compress
    simplify_before_last_compress = \
        core_config.eigentensor_simplify_before_last_compress
    compress_before_solve = core_config.eigentensor_compress_before_solve
    simplify_before_solve = core_config.eigentensor_simplify_before_solve
    solve_mode = core_config.eigentensor_solve_mode

    # If the rotation matrices are integer matrices, change type to int
    rotations = _prepare_rotations(rotations, integer_tolerance)
    # TODO: Should the rotation matrices be double checked here?

    # Get the constraint matrix encoding the multiplicity symmetry
    M = _get_multiplicity_constraint(prototype)  # M is integer matrix
    # TODO: Should the constraint matrix be double checked?

    if compress_mode == 'symbolic':
        M = sympy.SparseMatrix(M)

    for R, perm in zip(rotations, permutations):
        # M_tmp will be the same type as the rotations
        M_tmp = _get_numpy_symmetry_constraint(perm, R)
        # Small elements might be introduced by einsum if rotations are not int
        M_tmp[np.abs(M_tmp) < integer_tolerance] = 0  # TODO: Fix conf
        # Compress (combine) the new constraint matrix with the previous
        M = _compress(M, M_tmp, compress_mode, simplify_before_compress)

    # TODO: Sane check assembled constraint matrix

    if simplify_before_last_compress:
        M = _nsimplify(M)

    if compress_before_solve == 'symbolic':
        M = sympy.SparseMatrix.rref(M)[0]
    elif compress_before_solve == 'numeric':
        M = lu(M)[2]

    if simplify_before_solve:
        M = _nsimplify(M)

    if solve_mode == 'symbolic':
        M = sympy.SparseMatrix(M)
        eigentensors = _solve_symbolic(M)
    elif solve_mode == 'numeric':
        eigentensors = _solve_numeric(M)

    # TODO: summarize computation

    # Check so that no pair of eigentensors are equal
    for i, j in itertools.combinations(range(len(eigentensors)), 2):
        assert not np.allclose(eigentensors[i], eigentensors[j])

    # TODO: More et-checks, e.g. they solve the original constraints.

    return eigentensors
'''
