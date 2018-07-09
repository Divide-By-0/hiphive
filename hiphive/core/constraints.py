import sympy
from scipy.sparse import coo_matrix
import numpy as np
import itertools

from ..io.logging import logger
from .utilities import SparseMatrix
from .tensors import rotate_tensor

logger = logger.getChild('sum_rules')


def create_constraint_map(cs):

    logger.info('Starting constructing constraint matrices')

    # First we need to know the global index of a eigentensor given which
    # orbit it belongs to.
    params = []
    n = 0
    for orbit_index, orbit in enumerate(cs.orbits):
        nParams_in_orbit = len(orbit.eigentensors)
        params.append(list(range(n, n + nParams_in_orbit)))
        n += nParams_in_orbit

    # If we dont want the sum rules an eye matrix is created instead.
    if cs.sum_rules is False:
        row = list(range(n))
        col = list(range(n))
        data = [1.0]*n
        cs._cvs = coo_matrix((data, (row, col)), shape=(n, n))
        return None

    # The lookup is a fast way to get the eigentensors given a cluster Also the
    # orbit index is bundled to quickly find the correct parameter indices
    lookup = {}
    for orbit_index, orbit in enumerate(cs.orbits):
        for of in orbit.orientation_families:
            for cluster_index, perm_index in zip(of.cluster_indices,
                                                 of.permutation_indices):
                cluster = cs._cluster_list[cluster_index]
                perm = cs._permutations[perm_index]
                lookup[tuple(cluster)] = [et.transpose(perm) for et in
                                          of.eigentensors], orbit_index

    # Init just one row to be able to stack. n is the total number of
    # eigentensors
    M = SparseMatrix(1, n, 0)  # This is the constraint matrix
    for order in cs.cutoffs.orders:
        logger.debug('Order {}: '.format(order))

        # Find which minimal amount of prefixes that is needed
        # Essentially they are all the prototypes of order one less still
        # compatible with the cutoff.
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

        m = SparseMatrix(3**order, M.shape[1], 0)  # intermediate matrix
        # Now loop over the prefix and add the last atom index
        for prefix in prefix_list:
            m *= 0
            cluster = list(prefix) + [None]
            for i in range(len(cs._atom_list)):
                cluster[-1] = i
                tmp = lookup.get(tuple(sorted(cluster)))
                if tmp is None:
                    continue
                ets, orbit_index = tmp
                inv_argsort = np.argsort(np.argsort(cluster))
                ets = [et.transpose(inv_argsort) for et in ets]
                for et, col in zip(ets, params[orbit_index]):
                    et_flat = et.flatten()
                    for j in et_flat.nonzero()[0]:
                        m[j, col] += sympy.nsimplify(et_flat[j])
            M = SparseMatrix.vstack(M, m)
            # only compress if there are very many elements
            if M.nnz() > 1e6:  # TODO: tol
                M = SparseMatrix.rref(M)[0]

    logger.debug('Finished constructing constraint matrices')
    logger.info('Constraint matrix with shape {}x{}={} elements'
                .format(M.shape[0], M.shape[1], M.shape[0]*M.shape[1]))
    logger.info('Number of non zero elements: {} ({:.3f}%)'
                .format(M.nnz(), M.nnz()/(M.shape[0]*M.shape[1])))

    logger.info('Starting constructing constraint vectors')
    nullspace = M.nullspace()
    logger.debug('Assembling solutions...')
    row = []
    col = []
    data = []
    for c, vec in enumerate(nullspace):
        for r, _, v in vec.row_list():
            row.append(r)
            col.append(c)
            data.append(np.float64(v))
    # This is the final product, the constraint map (or constraint vectors)
    cs._cvs = coo_matrix((data, (row, col)), shape=(len(vec), len(nullspace)))

    logger.info('{} degrees of freedom'.format(cs._cvs.shape[1]))
    logger.debug('Finished constructing constraint vectors')


R1 = np.zeros((3, 3), dtype=np.int64)
R1[2, 1] = -1
R1[1, 2] = 1
R2 = np.zeros((3, 3), dtype=np.int64)
R2[0, 2] = -1
R2[2, 0] = 1
R3 = np.zeros((3, 3), dtype=np.int64)
R3[1, 0] = -1
R3[0, 1] = 1

infinitesimal_rotations_cart = [R1, R2, R3]


def enforce_rotational_invariance(cs):

    nfree = cs._cvs.shape[1]

    params = []
    n = 0
    for orbit_index, orbit in enumerate(cs.orbits):
        nParams_in_orbit = len(orbit.eigentensors)
        params.append(list(range(n, n + nParams_in_orbit)))
        n += nParams_in_orbit

    M = SparseMatrix(1, n, 0)

    lookup = {}
    for orbit_index, orbit in enumerate(cs.orbits):
        for of in orbit.orientation_families:
            for cluster_index, perm_index in zip(of.cluster_indices,
                                                 of.permutation_indices):
                cluster = cs._cluster_list[cluster_index]
                perm = cs._permutations[perm_index]
                lookup[tuple(cluster)] = [et.transpose(perm) for et in
                                          of.eigentensors], orbit_index

    Ms = []
    if True:
        for i in range(len(cs._prim)):
            prefix = (i,)
            M = rotation_sum_rule(lookup, prefix, params, cs.atom_list,
                                  cs._prim, M, cs)
        Ms.append(M)
#    if False:
#        M = SparseMatrix(1, n, 0)
#        M = gazis_wallis(lookup, params, cs.atom_list,
#                         cs._prim, M, cs)
#        Ms.append(M)
    if True:
        M = SparseMatrix(1, n, 0)
        M = huang(lookup, params, cs.atom_list,
                  cs._prim, M, cs)
        Ms.append(M)

#    for orbit in itertools.chain(cs.orbits, cs._dropped_orbits):
#        prototype = cs.cluster_list[orbit.prototype_index]
#        M = rotation_sum_rule(lookup, prototype, params, cs.atom_list,
#                              cs._prim, M, cs)
    logger.debug('Finished constructing constraint matrices')
    logger.info('Constraint matrix with shape {}x{}={} elements'
                .format(M.shape[0], M.shape[1], M.shape[0]*M.shape[1]))
    logger.info('Number of non zero elements: {} ({:.3f}%)'
                .format(M.nnz(), M.nnz()/(M.shape[0]*M.shape[1])))


#    from collections import defaultdict
#    tmp = defaultdict(lambda: 0)
#    for _, _, v in M.row_list():
#        v = np.abs(np.float64(v))
#        exp = np.log10(v)
#        exp = exp.round(2)
#        tmp[exp] += 1
#    #print(tmp)
#
#    tmp = []
#    for _, _, v in M.row_list():
#        if v not in tmp:
#            tmp.append(v)
#    #print(tmp)

    cvs_trans = cs._cvs

    for i, M in enumerate(Ms):
        row = []
        col = []
        data = []
        for r, c, v in M.row_list():
            row.append(r)
            col.append(c)
            data.append(np.float64(v))
        M = coo_matrix((data, (row, col)), shape=M.shape)
        Ms[i] = M.dot(cvs_trans)

    cs._rotational_constraint = Ms
    return None

    nullspace = []
    mode = 'dense'
    tol = 1e-3
    if mode == 'svds':
        from scipy.sparse.linalg import svds
        (_, s, vh) = svds(M, k=nfree-1, which='SM',# maxiter=None, tol=None,
                          return_singular_vectors='vh')
        for eigval, eigvec in zip(s, vh):
            if np.isnan(eigval) and np.linalg.norm(M.dot(eigvec)) < tol:
                nullspace.append(eigvec)
                print('--> ', eigval)
            elif abs(eigval) < tol:
                nullspace.append(eigvec)
                print('--> ', eigval)
            else:
                print(eigval, type(eigval))
    elif mode == 'dense':
        _, s, vh = np.linalg.svd(M.toarray())
        for eigval, eigvec in zip(s, vh):
            if abs(eigval) < tol:
                nullspace.append(eigvec)
                print('--> ', eigval)
            else:
                print(eigval)
    for i, sol1 in enumerate(nullspace):
        for sol2 in nullspace[i+1:]:
            assert np.dot(sol1, sol2) < tol

    row = []
    col = []
    data = []
    for c, vec in enumerate(nullspace):
        for r, value in enumerate(vec):
            row.append(r)
            col.append(c)
            data.append(value)
    M = coo_matrix((data, (row, col)), shape=(len(vec), len(nullspace)))

    cs._cvs = cs._cvs.dot(M)
    logger.info('{} degrees of freedom after rotational constraint'.format(cs._cvs.shape[1]))


def gazis_wallis(lookup, params, atom_list, prim, M, cs):
    m = SparseMatrix(3**4, M.shape[1], 0)

    def map(a, b, c, d):
        return d + 3 * c + 9 * b + 27 * a

    def X(i, j):
        pi = atom_list[i].pos(prim.basis, prim.cell)
        pj = atom_list[j].pos(prim.basis, prim.cell)
        return pi - pj

    for i in range(len(prim)):
        for j in range(len(atom_list)):
            ets, orbit_index = lookup.get(tuple(sorted((i, j))), (None, None))
            if ets is None:
                continue
            inv_perm = np.argsort(np.argsort((i, j)))
            et_indices = params[orbit_index]
            for et, et_index in zip(ets, et_indices):
                et = et.transpose(inv_perm)
                for a, b, c, d in itertools.product(range(3), repeat=4):
                    row = map(a, b, c, d)
                    m[row, et_index] = ((et[a, c] * X(i, 0)[b] - et[b, c] * X(i, 0)[a]) * X(j, 0)[d] +
                                        (et[b, d] * X(i, 0)[a] - et[a, d] * X(i, 0)[b]) * X(j, 0)[c])
    M = SparseMatrix.vstack(M, m)
    return M


def huang(lookup, params, atom_list, prim, M, cs):

    m = SparseMatrix(3**4, M.shape[1], 0)

    def X(i, j):
        pi = atom_list[i].pos(prim.basis, prim.cell)
        pj = atom_list[j].pos(prim.basis, prim.cell)
        return pi - pj

    for i in range(len(prim)):
        for j in range(len(atom_list)):
            ets, orbit_index = lookup.get(tuple(sorted((i, j))), (None, None))
            if ets is None:
                continue
            inv_perm = np.argsort(np.argsort((i, j)))
            et_indices = params[orbit_index]
            for et, et_index in zip(ets, et_indices):
                et = et.transpose(inv_perm)
                Rij = X(i, j)
                Cij = np.einsum(et, [0, 1], Rij, [2], Rij, [3])
                Cij -= Cij.transpose([2, 3, 0, 1])
                for k in range(3**4):
                    m[k, et_index] += Cij.flat[k]
    M = SparseMatrix.vstack(M, m)
    return M

def rotation_sum_rule(lookup, prefix, params, atom_list, prim, M, cs):

    order = len(prefix)

#    V = prim.cell
    V = np.eye(3)
    V_inv = np.linalg.inv(V)

    infinitesimal_rotations = []
    for R in infinitesimal_rotations_cart:
        infinitesimal_rotations.append(np.linalg.multi_dot([V_inv.T, R, V.T]))

    for i, R in enumerate(infinitesimal_rotations):
        if np.allclose(R, R.round(0)):
            new_R = R.round(0)
            new_R = new_R.astype(np.int64)
            assert np.allclose(new_R, R)
            infinitesimal_rotations[i] = new_R

    m = SparseMatrix(27, M.shape[1], 0)
    #m = SparseMatrix(3**order, M.shape[1], 0)

    for R in infinitesimal_rotations:
        m *= 0
#        ets, orbit_index = lookup.get(tuple(prefix), (None, None))
#        if ets is not None and not (cs._paul_style and order == cs.cutoffs.orders[-1]):
#            et_indices = params[orbit_index]
#            for i in range(order):
#                for et, et_index in zip(ets, et_indices):
#                    indices = list(range(order))
#                    indices[i] = order
#                    rotated_et = np.einsum(et, indices, R, [order, i])
#                    et_flat = rotated_et.flatten()
#                    for j in et_flat.nonzero()[0]:
#                        m[j, et_index] += et_flat[j]
#                        m[j, et_index] += sympy.nsimplify(et_flat[j])
        cluster = list(prefix) + [None]
        for a in range(len(atom_list)):
            cluster[-1] = a
            pos = atom_list[a].pos(prim.basis, prim.cell) - atom_list[cluster[0]].pos(prim.basis, prim.cell)
            #spos = atom_list[a].spos(prim.basis)
#            old_spos = spos
#            spos = spos.round(0).astype(np.int64)
#            assert np.allclose(old_spos, spos)
            ets, orbit_index = lookup.get(tuple(sorted(cluster)), (None, None))
            if ets is None:
                continue
            inv_perm = np.argsort(np.argsort(cluster))
            et_indices = params[orbit_index]
            for et, et_index in zip(ets, et_indices):
                et = et.transpose(inv_perm)
                rotated_et = np.einsum(et, [0,1], pos, [2]) - np.einsum(et, [0,2], pos, [1])
#                rotated_et = np.einsum(et, list(range(order + 1)),
#                                       R, [order, order + 1],
#                                       pos, [order + 1])
                et_flat = rotated_et.flatten()
                for j in et_flat.nonzero()[0]:
                    m[j, et_index] += et_flat[j]
#                    m[j, et_index] -= sympy.nsimplify(et_flat[j])
        M = SparseMatrix.vstack(M, m)
#        if M.nnz() > 1e6:  # TODO: tol
#            M = SparseMatrix.rref(M)[0]
    return M
