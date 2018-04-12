import numpy as np
import numpy
import scipy as sp
import sympy
import scipy
from math import gcd
from functools import reduce
from scipy.sparse.linalg import spsolve
from scipy.sparse import csr_matrix

'''
def find_nullspace(M):
    state = analyze_matrix(M)
    M_pre_proc, state_pre_proc = pre_process_matrix(M, state)
    nullspace = _find_nullspace(M_pre_proc, state_pre_proc)
    validate_nullspace(nullspace, M_pre_proc, state_pre_proc)
    validate_nullspace(nullspace, M, state)
    return nullspace
'''


def lcm(a, b):
    """Return lowest common multiple."""
    return a * b // gcd(a, b)


def compress_matrix(M):
    rows = []
    for i, row in enumerate(M.rows):
        if len(row) > 0:
            rows.append(i)
    return M[rows]


def get_pivots(M):
    pivots = []
    for row in M.rows:
        if len(row) > 0:
            pivots.append(min(row))
        else:
            pivots.append(M.shape[1])
    return pivots


def pivot_matrix(M):
    pivots = get_pivots(M)
    argsort = np.argsort(pivots)
    return M[argsort]


def row_reduce(M):
    nRows = M.shape[0]
    for i in range(nRows):
        M = pivot_matrix(M)
        if len(M.rows[i]) == 0:
            break
        pivot_col = M.rows[i][0]
        pivot = M.data[i][0]
        if pivot < 0:
            M[i] *= -1
            pivot = -pivot
        for j in range(i + 1, nRows):
            if M.rows[j][0] > pivot_col:
                break
            pivot2 = M.data[j][0]
            if pivot2 < 0:
                M[j] *= -1
                pivot2 = -pivot2
            m = lcm(pivot, pivot2)
            M[j] *= (m // pivot2)
            M[j] -= M[i] * (m // pivot)
            if len(M.data[j]) > 0:
                M[j] /= reduce(gcd, M.data[j])
    M = pivot_matrix(M)
    return M


def _back_subst(M):
    M = compress_matrix(M)
    pivots = get_pivots(M)
    free = list(set(range(M.shape[1])) - set(pivots))
    A = csr_matrix(M[:, pivots])
    arrs = []
    for i in free:
        arr = spsolve(A, -M[:, i])
        arr2 = np.zeros(M.shape[1])
        arr2[i] = 1
        for j, v in zip(pivots, arr):
            arr2[j] = v
        arrs.append(arr2)
    return arrs


def nullspace(M):
    M_original = M
    M = compress_matrix(M)
    M = row_reduce(M)
    null = _back_subst(M)
    for arr in null:
        assert not np.any(M_original @ arr)
    return null


def pre_process_matrix(M, state):
    pass


def analyze_matrix(M):

    class state:
        pass

    state.type = get_type(M)

    state.is_sparse = is_sparse(M)

    state.numeric_type = get_numeric_type(M, state)

    return state


def get_type(M):
    if type(M) is numpy.ndarray:
        return 'numpy'
    elif scipy.sparse.issparse(M):
        return 'numpy'
    elif type(M) is sympy.Matrix:
        return 'sympy'
    raise Exception


def is_sparse(M, state):
    # TODO: Fix error handling
    if state.type == 'numpy':
        return sp.sparse.issparse(M)
    elif state.type == 'sympy':
        matrix_type = type(M)
        if matrix_type is sympy.sparse.Matrix:
            return True
        elif matrix_type is sympy.dense.Matrix:
            return False
        else:
            # TODO: Fix error msg
            raise Exception


def get_numeric_type(M, state):
    if state.type == 'numpy':
        if M.dtype == np.int64:
            return 'int'
        elif M.dtype == np.float64:
            return 'float'
        raise Exception
    elif state.type == 'sympy':
        if state.is_sparse:
            elements = (i for _, _, i in M.row_list())
        else:
            elements = M
        for i in elements:
            if type(i) == sympy.Float:
                return 'float'
        return 'sympy'
