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
from .tensors import rotate_tensor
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
    logger.debug('Symmetrizing tensor')

    ets = _init_ets_from_label_symmetry(prototype)

    constraint_matrix = \
        _construct_constraint_matrix(ets, scaled_rotations, permutations)

    ets = _calculate_nullspace(constraint_matrix, ets)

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
def _construct_constraint_matrix(ets, rotations, permutations):
    order = len(ets[0].shape)
    dim = 3**order
    # This is the matrix
    #M = coo_matrix((dim, len(ets)), dtype=np.float64)
    M = np.zeros((dim, len(ets)), dtype=np.int64)
    m_dense = np.zeros(shape=M.shape, dtype=np.int64)
    for R, p in zip(rotations, permutations):

        for i, et in enumerate(ets):
            tmp = rotate_tensor(et.transpose(np.argsort(p)), R)
            tmp = tmp - et
            m_dense[:, i] = tmp.flatten()
        #m_sparse = coo_matrix(m_dense)
        #M = vstack([M, m_sparse])
        M = np.vstack([M, m_dense])

    M_sym = SparseMatrix.zeros(*M.shape)

    for v, (i, j) in enumerate(zip(*M.nonzero())):
        M_sym[i, j] = sympy.nsimplify(M[i,j])#M.data[v])

    return M_sym


def _calculate_nullspace(M, ets):

    nullspace = M.nullspace()
    new_ets = []
    dim = 3**len(ets[0].shape)
    for col in nullspace:
        new_et = np.zeros(ets[0].shape)
        for i, et in zip(col, ets):
            new_et += np.float64(i) * et
        new_ets.append(new_et)


    return new_ets
