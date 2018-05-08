"""
The ``eigentensor_symmetrizer`` module contains the main function and helper
functions for calculating the eigentensors of a force constant given the
eigensymmetries. The main function is called get_eigentensors.
"""

import numpy as np
import itertools
import sympy
from .tensors import rotate_tensor, get_einsum_path
from ..io.logging import logger
from .utilities import SparseMatrix


logger = logger.getChild('eigensymmetries')


def get_eigentensors(cs):
    """
    The iterative solver is based on the idea that it is faster to calculate
    the partial ets from one symmetry and then apply the next symmetry instead
    of creating one large constraint matrix and solving it all at once.

    The input is some set of partial eigentensors, e.g. from the permutation
    index symmetry function, together with the rotations and permutations for
    the force constant in question. The rotations must be in scaled coordinated
    and should be integer.
    """
    for orbit in cs.orbits:
        prototype_cluster = cs._cluster_list[orbit.prototype_index]
        ets = init_ets_from_label_symmetry(prototype_cluster)

        einsum_path = create_einsum_path(orbit.order)

        for rotation_index, permutation_index in orbit.eigensymmetries:

            R = cs._rotations[rotation_index]
            p = cs._permutations[permutation_index]

            # Skip if the symmetry is the trivial identity 
            if np.allclose(R, np.eye(3)) and p == tuple(range(orbit.order)):
                continue

            p_inv = np.argsort(p)

            # Create the intermediate constraint matrix
            M = SparseMatrix.zeros(3**orbit.order, len(ets))
            populate_constraint_matrix(M, ets, R, p_inv, einsum_path)

            nullspace = M.nullspace()

            new_ets = []
            for solution in nullspace:
                solution = renormalize_to_integer(solution)
                new_ets.append(assemble_new_eigentensor(ets, solution))
            ets = new_ets

            if len(ets) == 0:
                break

        orbit.eigentensors = ets


def populate_constraint_matrix(M, ets, R, p_inv, einsum_path):
    for i, et in enumerate(ets):
        tmp = rotate_tensor(et.transpose(p_inv), R, path=einsum_path)
        tmp = tmp - et
        for j, v in enumerate(tmp.flat):
            if v != 0:
                M[j, i] = v


def create_einsum_path(order):
    indices_list = [list(range(order))]
    for i in range(order):
        indices_list.append([i, order + i])
    return get_einsum_path(indices_list)


def init_ets_from_label_symmetry(cluster):
    """ This function creates eigentensor which fulfill the atom label
    symmetry. The only information needed is the corresponding cluster
    """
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


def assemble_new_eigentensor(eigentensors, solution):
    new_eigentensor = np.zeros(eigentensors[0].shape, dtype=np.int64)
    for parameter, eigentensor in zip(solution, eigentensors):
        new_eigentensor += np.int64(parameter) * eigentensor
    return new_eigentensor


def renormalize_to_integer(vector):
    gcm = 1  # greates common multiple
    for v in vector:
        if v.is_Integer:
            continue
        den = v.q  # Denomonator
        gcd = sympy.gcd(gcm, den)  # greates common divisor
        tmp = den / gcd
        gcm = gcm * tmp
    # Now all elements should be smallest possible integers
    vector = vector * gcm
    return vector
