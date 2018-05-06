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
    """ Loop over all orbits and create a list with the actual rotation
    matrices and permutations defining the eigensymmetry. Pass them to
    symmetrize_tensor together with the cluster (for atom label symmetries)
    """
    for orbit_index, orbit in enumerate(cs.orbits):
        R_list = []
        p_list = []
        for eigensymmetry in orbit.eigensymmetries:
            R_list.append(cs.rotation_matrices[eigensymmetry[0]])
            p_list.append(cs._permutations[eigensymmetry[1]])
        cluster = cs._cluster_list[orbit.prototype_index]

        orbit.eigentensors = symmetrize_tensor(R_list, p_list, cluster)


def symmetrize_tensor(scaled_rotations, permutations, prototype):
    """ First init the eigentensor via the atom label symmetries and then send
    them, together with the rotations and permutations to the iterative solver
    """
    ets = init_ets_from_label_symmetry(prototype)

    ets = iterative_solver(ets, scaled_rotations, permutations)

    return ets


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


def iterative_solver(ets, rotations, permutations):
    """
    The iterative solver is based on the idea that it is faster to calculate
    the partial ets from one symmetry and then apply the next symmetry instead
    of creating one large constraint matrix and solving it all at once.

    The input is some set of partial eigentensors, e.g. from the permutation
    index symmetry function, together with the rotations and permutations for
    the force constant in question. The rotations must be in scaled coordinated
    and should be integer.
    """

    order = len(ets[0].shape)
    dim = 3**order

    # Einsum can be sped up by giving a contraction path
    indices_list = [list(range(order))]
    for i in range(order):
        indices_list.append([i, order+i])
    path = get_einsum_path(indices_list)

    for R, p in zip(rotations, permutations):

        assert R.dtype == np.int32, (R, R.dtype)  # int32 from spglib

        # Skip if the symmetry is trivial
        if np.allclose(R, np.eye(3)) and p == tuple(range(order)):
            continue

        p_inv = np.argsort(p)

        # Assemble the intermediate constraint matrix
        M_sym = SparseMatrix.zeros(dim, len(ets))
        for i, et in enumerate(ets):
            tmp = rotate_tensor(et.transpose(p_inv), R, path=path)
            tmp = tmp - et
            assert tmp.dtype == np.int64  # TODO: This should not be neccessary
            for j, v in enumerate(tmp.flat):
                if v != 0:
                    M_sym[j, i] = v

        nullspace = M_sym.nullspace()

        new_ets = []
        for col in nullspace:  # col is a solution vector
            # Make sure the parameters are integer and not to large
            gcm = 1  # greates common multiple
            for i in col:
                if int(i) == i:
                    continue
                i = sympy.Rational(i)
                den = i.q  # Denomonator
                gcd = sympy.gcd([gcm, den])  # greates common divisor
                tmp = den / gcd
                gcm = gcm * tmp
            # Now all elements should be smallest possible integers
            col = col * gcm

            new_et = np.zeros([3] * order, dtype=np.int64)
            for i, et in zip(col, ets):
                # TODO: paranoid...
                assert np.isclose(np.int64(i), np.float64(i)), i
                new_et += np.int64(i) * et
            new_ets.append(new_et)
        ets = new_ets

        # Return early if the FC is prohibited by symmetry (0,0,0) etc in cubic
        if not ets:  # ets empty
            return ets

    return ets
