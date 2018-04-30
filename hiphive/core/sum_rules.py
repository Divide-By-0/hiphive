import sympy
from scipy.sparse import coo_matrix
import itertools
import numpy as np
from scipy.linalg import lu

from . import core_config
from .tensors import rotation_to_cart_coord, rotate_tensor
from ..io.logging import logger, Progress
from .utilities import SparseMatrix


def get_sum_rule_constraint_matrices(cs):


    # Create a lookup dict to store the eigentensors for each cluster
    lookup = {}
    for orbit_index, orbit in enumerate(cs.orbits):
        for of in orbit.orientation_families:
            R = cs.rotation_matrices[of.symmetry_index]
            of.eigentensors = []
            for et in orbit.eigentensors:
                rotated_et = rotate_tensor(et, R.T)
                of.eigentensors.append(rotated_et)
            for cluster_index, perm_index in zip(of.cluster_indices,
                                                 of.permutation_indices):
                cluster = cs._cluster_list[cluster_index]
                perm = cs._permutations[perm_index]
                lookup[tuple(cluster)] = [et.transpose(perm) for et in
                                          of.eigentensors], orbit_index

    # This is not the parameters but a mapping from order/index
    params = []
    n = 0
    for orbit_index, orbit in enumerate(cs.orbits):
        nParams_in_orbit = len(orbit.eigentensors)
        params.append(list(range(n, n + nParams_in_orbit)))
        n += nParams_in_orbit
    M = SparseMatrix(1, n, 0)
    # This is better described in the documentation
    for order in cs.cutoffs.orders:
        logger.info('Order {}: '.format(order))
        m = SparseMatrix(3**order, M.shape[1], 0)
        prefix_list = []
        if order == 2:
            for i in np.unique(cs.wyckoff_sites):
                prefix_list.append([i])
        else:
            for orbit in cs.orbits:
                if orbit.order != order - 1:
                    continue
                if (orbit.maximum_distance >
                        np.max(cs.cutoffs._cutoff_matrix[:, order - 2])):
                    continue
                prefix = list(cs.cluster_list[orbit.prototype_index])
                prefix_list.append(prefix)
            for orbit in cs._dropped_orbits:
                if orbit.order != order - 1:
                    continue
                if (orbit.maximum_distance >
                        np.max(cs.cutoffs._cutoff_matrix[:, order - 2])):
                    continue
                prefix = list(cs.cluster_list[orbit.prototype_index])
                prefix_list.append(prefix)
        for prefix in prefix_list:
            m *= 0
            cluster = list(prefix) + [None]
            for i in range(len(cs._atom_list)):
                cluster[-1] = i
                try:
                    ets, orbit_index = lookup[tuple(sorted(cluster))]
                except KeyError:
                    continue
                inv_argsort = np.argsort(np.argsort(cluster))
                ets = [et.transpose(inv_argsort) for et in ets]
                for et, col in zip(ets, params[orbit_index]):
                    et_flat = et.flatten()
                    for j in et_flat.nonzero()[0]:
                        m[j, col] += et_flat[j]
            M = SparseMatrix.vstack(M, m)
            if M.nnz() > 1e6:
                M = SparseMatrix.rref(M)[0]
    
    row = []
    col = []
    data = []
    for r, c, v in M.col_list():
        row.append(r)
        col.append(c)
        data.append(np.float64(v))
    M_scipy = coo_matrix((data, (row, col)), shape=M.shape)
    cs._constraint_matrix = M_scipy

def _get_constraint_vectors(cs):
    """ Constructs the map from irreducible parameters to the real
    parameters.
    """
    M = SparseMatrix(*cs._constraint_matrix.shape, 0)
    for n, (i, j) in enumerate(zip(*cs._constraint_matrix.nonzero())):
        M[i,j] = sympy.nsimplify(cs._constraint_matrix.data[n])
    nullspace = M.nullspace()
    row = []
    col = []
    data = []
    for r, vec in enumerate(nullspace):
        for c, _, v in vec.row_list():
            row.append(r)
            col.append(c)
            data.append(v)
    cs._cvs = coo_matrix((data, (row, col)), shape=(r+1, len(vec)))
