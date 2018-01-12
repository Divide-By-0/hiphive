"""This module contains the main function + helper function which calculates
the eigentensors of a force constant given eigensymmetries. The main function
is called symmetrize_tensor.
"""

import numpy as np
import itertools
from scipy.linalg import lu  # Used for the numeric compression
import numbers  # Used to assert certain numbers are of integer like
from hiphive.io.logging import logger
import hiphive.core.core_config as core_config
from hiphive.core.utilities import rotate_tensor

# Try to import the non standard library sympy.
try:
    import sympy
    logger.debug('Sympy present.')
except ImportError:
    # TODO: This is now only a warning but should be handled better. The
    # default core_config assumes sympy exist.
    logger.warning('Sympy not present! Check core config!')

# TODO: give better name
logger = logger.getChild('etsym')  # This is the module logger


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

    # TODO: Ref the thesis

    '''
    # TODO: Add parameters to docstring?
    # TODO: This function could use a separate unit test

    logger.debug('Constructing multiplicity constraint matrix')

    # First assert that the cluster is sorted and consists of int types.
    # TODO: Should this be a separate function?
    for i in cluster:
        assert_text = 'cluster should have ints! {}'.format(cluster)
        assert isinstance(i, numbers.Integral), assert_text
    assert_text = 'cluster is not sorted! {}'.format(cluster)
    assert sorted(cluster) == list(cluster), assert_text
    # TODO: More checks? Non negative?

    order = len(cluster)

    logger.debug('Got cluster {}, order {}'.format(cluster, order))

    # Find the multiplicities of each atom
    # E.g. [0,0,1,3,3,3] -> [2,1,3]
    multiplicities = np.unique(cluster, return_counts=True)[1]
    # TODO: Check multiplicities?

    logger.debug('Cluster multiplicities {}'.format(multiplicities))

    # Transforms a multi-index to a number by interpreting it in base-3
    # order=3 -> bcv = [3**2, 3**1, 3**0]
    # E.g. flatten([0,2,1]) = 0*9+2*3+1*1=7
    # TODO: Could this be solved more elegant?
    bcv = np.power(3, list(reversed(range(order))))

    def flatten(indices):
        return np.dot(indices, bcv)
    # TODO: Assert that this inner function work as expected? Unittest?

    # dim is the number of elements in the force constant and the resulting
    # constrait matrix maps multi-indices to sorted equivalent
    dim = 3**order
    M = np.zeros((dim, dim), dtype=np.int64)  # TODO: np.int64 or int?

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
    M -= np.eye(3**order, dtype=np.int64)  # TODO: np.int64 or int?

    # TODO: Sane checks? logger output?
    return M


def _get_numpy_symmetry_constraint(perm, R):
    # TODO: More docstring with parameters?
    # TODO: Ref thesis
    order = len(perm)
    assert order > 1, 'The permutation must be at least two long'
    dim = 3**order
    a = list(range(order))
    b = list(range(order, order + order))
    perm_inv = np.argsort(perm)
    einsum_input = []
    for i in range(order):
        einsum_input.append(R)
        einsum_input.append([b[perm_inv[i]], a[i]])
    M = np.einsum(*einsum_input)
    # TODO: Make sure the reshape is correct. Unit test?
    M = M.reshape((dim, dim))
    M -= np.eye(dim, dtype=M.dtype)
    return M


def _compress(M, M_tmp, compress_mode, simplify):
    """Combines two constraint matrices into one and can also compress the
    resulting recatngular matrix by symbolic or numeric techinques
    """
    # TODO: If compress_mode is numeric the code assumes M and M_tmp is numpy
    # ndarrays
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
            # Reshape the vector representation of the eigentensor to ndarray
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

def init_M(cluster):
    ets = []
    order = len(cluster)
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

def _sym(ets, R, p):
    dim = 3**len(ets[0].shape)
    M = np.zeros((dim, len(ets)))
    for i, et in enumerate(ets):
        tmp = rotate_tensor(et.transpose(p), R)
        tmp = et - tmp
        M[:, i] = tmp.flatten()
    M[np.abs(M) < 1e-12] = 0
    M_sym = sympy.SparseMatrix.zeros(*M.shape)
    if R.dtype is np.float64:
        for i, j in zip(*M.nonzero()):
            M_sym[i, j] = sympy.nsimplify(M[i, j])
    else:
        for i, j in zip(*M.nonzero()):
            M_sym[i, j] = M[i, j]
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
    return new_ets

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

    Returns
    -------
    eigentensors : list of ndarrays
        A list of eigentensors represented as ndarrays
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
    ets = init_M(prototype)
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
