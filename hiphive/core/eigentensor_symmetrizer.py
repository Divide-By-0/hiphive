"""
The ``eigentensor_symmetrizer`` module contains the main function and helper
functions for calculating the eigentensors of a force constant given the
eigensymmetries. The main function is called symmetrize_tensor.
"""

import numpy as np
import itertools
import sympy
from scipy.sparse import coo_matrix, vstack
from .core_config import core_config
from .tensors import rotate_tensor, get_einsum_path
from ..io.logging import logger
from .utilities import SparseMatrix


config = core_config.eigensymmetries

# TODO: give better name
logger = logger.getChild('eigensymmetries')  # This is the module logger


def get_eigentensors(cs):

    for order in cs.cutoffs.orders:
        for orbit_index, orbit in enumerate(cs.orbits):
            if orbit.order != order:
                continue
            R_list = []
            p_list = []
            for eigensymmetry in orbit.eigensymmetries:
                R_list.append(cs.rotation_matrices[eigensymmetry[0]])
                p_list.append(cs._permutations[eigensymmetry[1]])
            cluster = cs._cluster_list[orbit.prototype_index]

            orbit.eigentensors = symmetrize_tensor(R_list, p_list, cluster)


def symmetrize_tensor(scaled_rotations, permutations, prototype):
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
    ets = _init_ets_from_label_symmetry(prototype)

    ets = iterative_solver(ets, scaled_rotations, permutations)

    return ets


def _init_ets_from_label_symmetry(cluster):
    order = len(cluster)
    assert sorted(cluster) == list(cluster)
    multiplicities = np.unique(cluster, return_counts=True)[1]
    ets = {}
    # Loop over all elements, represented by multi indices
    for multi_index in itertools.product([0, 1, 2], repeat=order):
        # Sort the multi index based on the multiplicities
        # e.g. cluster [1 1 2]
        # -> [z y x] == [y z x]
        sorted_multi_index = []
        j = 0
        for m in multiplicities:
            sorted_multi_index.extend(sorted(multi_index[j:j + m]))
            j += m
        sorted_multi_index = tuple(sorted_multi_index)
        if sorted_multi_index not in ets:
            ets[sorted_multi_index] = np.zeros([3]*order, dtype=np.int64)
        ets[sorted_multi_index][multi_index] = 1
    return list(ets.values())


#TODO: make sparse
def iterative_solver(ets, rotations, permutations):
    order = len(ets[0].shape)
    indices_list = [list(range(order))]
    for i in range(order):
        indices_list.append([i, order+i])
    path = get_einsum_path(indices_list)
    dim = 3**order
    # This is the matrix
    #M = coo_matrix((dim, len(ets)), dtype=np.float64)
    for R, p in zip(rotations, permutations):
        if np.allclose(R, np.eye(3)) and p == tuple(range(order)):
            continue
        p_inv = np.argsort(p)
        #M = np.zeros(shape=(dim, len(ets)), dtype=np.int64)
        M_sym = SparseMatrix.zeros(dim, len(ets))
        for i, et in enumerate(ets):
            tmp = rotate_tensor(et.transpose(p), R, path=path)
            tmp = tmp - et
            assert tmp.dtype == np.int64
            for j, v in enumerate(tmp.flat):
                if v != 0:
                    M_sym[j, i] = v
            #M[:, i] = tmp.flatten()
        #M_sym = SparseMatrix.zeros(*M.shape)
        #for v, (i, j) in enumerate(zip(*M.nonzero())):
        #    M_sym[i, j] = sympy.nsimplify(M[i, j])

        nullspace = M_sym.nullspace()

        new_ets = []
        for col in nullspace:
            gcm = 1
            for i in col:
                if int(i) == i: continue
                i = sympy.Rational(i)
                den = i.q
                gcd = sympy.gcd([gcm, den])
                tmp = den / gcd
                gcm = gcm * tmp
            col = col * gcm
            new_et = np.zeros([3] * order, dtype=np.int64)
            for i, et in zip(col, ets):
                assert np.isclose(np.int64(i), np.float64(i)), i
                new_et += np.int64(i) * et
            new_ets.append(new_et)
        ets = new_ets
        if not ets:
            return ets

    return ets
