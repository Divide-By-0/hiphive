import sympy
from scipy.sparse import coo_matrix
import itertools
import numpy as np
from scipy.linalg import lu

from . import core_config
from .tensors import rotation_to_cart_coord, rotate_tensor
from ..io.logging import logger, Progress
from .utilities import SparseMatrix


logger = logger.getChild('sum_rules')

def get_constraint_map(cs):

    logger.info('Starting constructing constraint matrices')
    params = []
    n = 0
    for orbit_index, orbit in enumerate(cs.orbits):
        nParams_in_orbit = len(orbit.eigentensors)
        params.append(list(range(n, n + nParams_in_orbit)))
        n += nParams_in_orbit

    if not cs.sum_rules:
        row = list(range(n))
        col = list(range(n))
        data = [1.0]*n
        cs._cvs = coo_matrix((data, (row, col)), shape=(n, n))
        return None

    lookup = {}
    for orbit_index, orbit in enumerate(cs.orbits):
        for of in orbit.orientation_families:
            for cluster_index, perm_index in zip(of.cluster_indices,
                                                 of.permutation_indices):
                cluster = cs._cluster_list[cluster_index]
                perm = cs._permutations[perm_index]
                lookup[tuple(cluster)] = [et.transpose(perm) for et in
                                          of.eigentensors], orbit_index

    M = SparseMatrix(1, n, 0)
    for order in cs.cutoffs.orders:
        logger.debug('Order {}: '.format(order))
        m = SparseMatrix(3**order, M.shape[1], 0)

        prefix_list = []
        if order == 2:
            for i in np.unique(cs.wyckoff_sites):
                prefix_list.append((i,))
        else:
            for orbit in cs.orbits:
                if orbit.order != order - 1:
                    continue
                if (orbit.maximum_distance >
                        np.max(cs.cutoffs._cutoff_matrix[:, order - 2])):
                    continue
                prefix = tuple(cs.cluster_list[orbit.prototype_index])
                prefix_list.append(prefix)
            for orbit in cs._dropped_orbits:
                if orbit.order != order - 1:
                    continue
                if (orbit.maximum_distance >
                        np.max(cs.cutoffs._cutoff_matrix[:, order - 2])):
                    continue
                prefix = tuple(cs.cluster_list[orbit.prototype_index])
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
                        m[j, col] += sympy.nsimplify(et_flat[j])
            M = SparseMatrix.vstack(M, m)
            if M.nnz() > 1e6:
                M = SparseMatrix.rref(M)[0]

    logger.info('Finished constructing constraint matrices')
    logger.info('Starting constructing constraint vectors')
    nullspace = M.nullspace()
    logger.info('Assembling solutions...')
    row = []
    col = []
    data = []
    for c, vec in enumerate(nullspace):
        for r, _, v in vec.row_list():
            row.append(r)
            col.append(c)
            data.append(np.float64(v))
    cs._cvs = coo_matrix((data, (row, col)), shape=(len(vec), len(nullspace)))
    logger.info('{} degrees of freedom'.format(cs._cvs.shape[1]))
    logger.info('Finished constructing constraint vectors')


