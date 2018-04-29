
import itertools
import numpy as np
from scipy.linalg import lu

from . import core_config
from .tensors import rotation_to_cart_coord, rotate_tensor
from ..io.logging import logger, Progress


def get_sum_rule_constraint_matrices(self, symbolic=True,
                                     rotational=False):
    """Returns the constraint matrices needed for imposing the
    (acoustic=translational) sum rule.

    Returns
    -------
    dict
        dictionary of constraint matrices, where the key is the order of
        the respective constraint matrix
    """

    compress_mode = core_config.sum_rule_constraint_mode
    simplify = core_config.sum_rule_constraint_simplify
    tol = core_config.integer_tolerance

    if compress_mode == 'symbolic':
        logger.debug('Using symbolic mode for sum rules')
        import sympy

    # First we need the rotations in cartesian coordinates
    R_cart = []
    for R in self.rotation_matrices:
        R_rot = rotation_to_cart_coord(R, self.prim.cell)
        assert np.allclose(np.dot(R_rot, R_rot.T), np.eye(3)), R_rot
        R_cart.append(R_rot)
    integer_rotations = True
    max_diff = 0
    for R in R_cart:
        max_diff = max(np.max(np.abs(R - R.round(0))), max_diff)
    integer_rotations = True if max_diff < tol else False
    if integer_rotations:
        logger.debug('Rotations close to int, changing type to int64')
        for i in range(len(R_cart)):
            R_cart[i] = np.int64(R_cart[i].round(0))

    # Create a lookup dict to store the eigentensors for each cluster
    lookup = {}
    integer_ets = True
    for orbit_index, orbit in enumerate(self.orbits):
        for of in orbit.orientation_families:
            R = R_cart[of.symmetry_index]
            of.eigentensors = []
            # Transform the eigentensors to cart. coord.
            for et in orbit.eigentensors:
                rotated_et = et.copy()
                if not np.allclose(rotated_et, rotated_et.round(0)):
                    integer_ets = False
                rotated_et = rotate_tensor(rotated_et, R.T)
#                    for i in range(orbit.order):
#                        rotated_et = np.tensordot(rotated_et, R.T,
#                                                  axes=((0,), (0,)))

                of.eigentensors.append(rotated_et)
            # Loop over all the cluster, permute the indices of the
            # ofs eigentensor and store the result in the lookup
            for cluster_index, perm_index in zip(of.cluster_indices,
                                                 of.permutation_indices):
                cluster = self._cluster_list[cluster_index]
                perm = self._permutations[perm_index]
                lookup[tuple(cluster)] = [et.transpose(perm) for et in
                                          of.eigentensors], orbit_index

    # Make sure the orbits are sorted by order
    previous_order = 2
    for orbit in self.orbits:
        assert orbit.order >= previous_order
        previous_order = orbit.order

    # This is not the parameters but a mapping from order/index
    params = {}
    for orbit_index, orbit in enumerate(self.orbits):
        order = orbit.order
        if order not in params:
            params[order] = {}
            nParams = 0
        nParams_in_orbit = len(orbit.eigentensors)
        params[order][orbit_index] = \
            list(range(nParams, nParams + nParams_in_orbit))
        nParams += nParams_in_orbit
    M = {}

    if integer_rotations and integer_ets:
        dtype = np.int64
    else:
        dtype = np.float64
    #if simplify:
    #    from .core.eigentensor_symmetrizer import _nsimplify

    # This is better described in the documentation
    for order in params.keys():
        nParams = max(params[order][max(params[order])]) + 1
        if compress_mode == 'symbolic':
            M[order] = sympy.SparseMatrix(nParams, nParams, 0)
        else:
            M[order] = np.zeros((nParams, nParams), dtype=dtype)
        logger.info('Order {}: '.format(order))
        prefix_list = []
        if order == 2:
            for i in np.unique(self.wyckoff_sites):
                prefix_list.append([i])
        else:
            for orbit in self.orbits:
                if orbit.order != order - 1:
                    continue
                if (orbit.maximum_distance >
                        np.max(self.cutoffs._cutoff_matrix[:, order - 2])):
                    continue
                prefix = list(self.cluster_list[orbit.prototype_index])
                prefix_list.append(prefix)
            for orbit in self._dropped_orbits:
                if orbit.order != order - 1:
                    continue
                if (orbit.maximum_distance >
                        np.max(self.cutoffs._cutoff_matrix[:, order - 2])):
                    continue
                prefix = list(self.cluster_list[orbit.prototype_index])
                prefix_list.append(prefix)
        bar = Progress(len(prefix_list))
        for prefix in prefix_list:
            bar.tick()
            M_aco = np.zeros((3**order, nParams), dtype=dtype)
            cluster = list(prefix) + [None]
            for i in range(len(self._atom_list)):
                cluster[-1] = i
                try:
                    ets, orbit_index = lookup[tuple(sorted(cluster))]
                except KeyError:
                    continue
                inv_argsort = np.argsort(np.argsort(cluster))
                ets = [et.transpose(inv_argsort) for et in ets]
                for et, col in zip(ets, params[order][orbit_index]):
                    M_aco[:, col] += et.flatten()
            M_aco[np.abs(M_aco) < tol] = 0
            if dtype is np.int64:
                assert np.allclose(M_aco, M_aco.round(0))
            if compress_mode == 'symbolic':
                if simplify:
                    M_aco = _nsimplify(M_aco)
                M_aco = sympy.SparseMatrix(M_aco)
                M[order] = sympy.SparseMatrix.vstack(M[order], M_aco)
                M[order] = sympy.SparseMatrix.rref(M[order])[0]
            else:
                M[order] = np.vstack((M[order], M_aco))
                M[order] = lu(M[order])[2]
        bar.close()
    if compress_mode == 'symbolic':
        M_dict = {}
        for order in sorted(M):
            M_tmp = np.zeros(M[order].shape)
            for i in range(M[order].shape[0]):
                for j in range(M[order].shape[1]):
                    M_tmp[i, j] = np.float64(M[order][i, j])
            M_dict[order] = M_tmp
        M = M_dict
    return M

# TODO: This can be refactored to a new module since it is general
def _get_constraint_vectors(self, constraint_matrices, tol=1e-11):
    """ Constructs the map from irreducible parameters to the real
    parameters.
    """
    simplify_before_compress = \
        core_config.constraint_vectors_simplify_before_compress
    compress_mode = core_config.constraint_vectors_compress_mode
    simplify_before_solve = \
        core_config.constraint_vectors_simplify_before_solve
    solve_mode = core_config.constraint_vectors_solve_mode
    cvs = {}
    for order, M in constraint_matrices.items():
        bar = Progress(tot=None, estimate_remaining=False)
        logger.info('Order {}:'.format(order))
        cvs[order] = []
        dim = M.shape[1]
        M[np.abs(M) < tol] = 0
        if simplify_before_compress:
            from .core.eigentensor_symmetrizer import _nsimplify
            M = _nsimplify(M)
        if compress_mode == 'symbolic':
            M = sympy.SparseMatrix(M)
            M = sympy.SparseMatrix.rref(M)[0]
        elif compress_mode == 'numeric':
            M = lu(M)[2]
        if simplify_before_solve:
            from .core.eigentensor_symmetrizer import _nsimplify
            M = _nsimplify(M)
        if solve_mode == 'symbolic':
            M = sympy.SparseMatrix(M)
            nullspace = M.nullspace()
            eig_vecs = []
            for col in nullspace:
                tmp = np.zeros(dim)
                for i, num in enumerate(col):
                    tmp[i] = np.float64(num)
                eig_vecs.append(tmp)
            eig_vals = np.zeros(len(eig_vecs))
        elif solve_mode == 'numeric':
            _, eig_vals, eig_vecs = np.linalg.svd(M)
        for i, (eig_val, eig_vec) in enumerate(zip(eig_vals, eig_vecs)):
            if abs(eig_val) < tol:
                cvs[order].append(eig_vec)
        cvs[order] = np.array(cvs[order])
        for i, j in itertools.combinations(range(len(cvs[order])), 2):
            norm = np.linalg.norm(cvs[order][i] - cvs[order][j])
            txt = 'Diff norm of cv {} and cv {} of order {} is {}'\
                  .format(i, j, order, norm)
            assert norm > tol, txt
            dot = np.dot(cvs[order][i], cvs[order][j])
            norm_i = np.linalg.norm(cvs[order][i])
            norm_j = np.linalg.norm(cvs[order][j])
            txt = 'cv {} and cv {} is not orthogonal, dot={}'\
                  .format(i, j, dot)
            assert abs(dot/(norm_i * norm_j)) < 1 - tol, txt
        bar.close()
    return cvs
