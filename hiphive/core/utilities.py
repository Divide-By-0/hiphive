import numpy as np
from ase.geometry import find_mic
from string import ascii_lowercase, ascii_uppercase
from itertools import permutations, product


def find_geometrical_center(positions):
    '''Return geometrical center of a point cloud.

    Parameters
    ----------
    positions : ndarray
        positions of points in cloud

    Returns
    -------
    ndarray
        geometrical center
    '''
    return np.sum(positions, axis=0)


def get_shells(positions, tol=1e-8):
    '''Sort positions based on distance from origin.

    Parameters
    ----------
    positions : ndarray
        positions of points in cloud
    tol : float
        tolerance for when two points should be considered to be in the same
        shell.

    The function will raise an exception if a point is within the tolerance
    of one point in the shell but not all. That is the width of the shell
    must be smaller than the tolerance, which should be smaller than the
    separation of the shells.

    Returns
    -------
    tuple of list of floats, list of list of ints
        The first element represents the mean radius of the shell
        while the second element is the grouping of the points for
        each radius.
    '''
    radii = np.array([np.linalg.norm(p) for p in positions])
    groups = []
    for i, r in enumerate(radii):
        for group in groups:
            matches = np.abs(radii[group] - r) < tol
            if np.all(matches):
                group.append(i)
                break
            elif np.any(matches):
                raise Exception('Inconsitent binning!')
        else:
            groups.append([i])
    mean_radii = np.zeros(len(groups))
    for i, group in enumerate(groups):
        mean_radii[i] = np.mean(radii[group])
    return mean_radii, groups


def kabsch(P, Q):
    '''Return the optimal rotation matrix connecting two paired sets of
    points according to the algorithm by Kabsch (see
    https://en.wikipedia.org/wiki/Kabsch_algorithm).

    Also see :func:`wahba`

    Parameters
    ----------
    P : ndarray
        first set of points
    Q : ndarray
        second set of points

    Returns
    -------
    ndarray
        rotation matrix
    '''
    A = np.dot(P.T, Q)
    V, S, W_T = np.linalg.svd(A)
    d = np.linalg.det(np.dot(W_T.T, V.T))
    det_mat = np.diag((1, 1, d))
    U = np.linalg.multidot((W_T.T, det_mat, V.T))
    return U


def wahba(w, v, a=None):
    '''Return the optimal rotation matrix connecting two paired sets of
    points according to the SVD based algorithm that solves the Wahba
    problem (see https://en.wikipedia.org/wiki/Wahba%27s_problem).

    Also see :func:`kabsch`

    Parameters
    ----------
    w : ndarray
        first set of points
    v : ndarray
        second set of points
    a : ndarray
        n optional set of weights for each point

    Returns
    -------
    ndarray
        rotation matrix
    '''
    if a is None:
        a = np.ones(len(v))
    B = np.einsum(a, [0], w, [0, 1], v, [0, 2])
    U, S, V_T = np.linalg.svd(B)
    M_33 = np.linalg.det(U) * np.linalg.det(V_T.T)
    M = np.diag([1, 1, M_33])
    R = np.linalg.multidot((U, M, V_T))
    return R


def get_wrapped_displacements(positions, ideal_positions, cell):
    '''Compute the smallest possible displacements from positions and
    ideal_positions given cell.

    Notes
    -----
    * uses `find_mic` from ASE
    * assumes `pbc=[True, True, True]`.

    Parameters
    ----------
    positions : array
        positions array
    ideal_positions : array
        ideal positions from which displacements are computed
    cell : array
        cell with shape (3,3)

    Returns
    -------
    array
        array with wrapped displacements
    '''

    displacements = []
    for pos, ideal_pos in zip(positions, ideal_positions):
        v_ij = np.array([pos - ideal_pos])
        displacements.append(find_mic(v_ij, cell, pbc=True)[0][0])
    return np.array(displacements)


def get_geometrical_radius(positions):
    '''Compute the geometrical size of a 3-dimensional point cloud. The
    geometrical size is defined as the average distance to the geometric
    center.

    Parameters
    ----------
    positions : list of 3-dimensional vectors
        positions of points in cloud

    Returns
    -------
    float
        geometric size of point cloud
    '''
    geometric_center = np.mean(positions, axis=0)
    return np.mean(np.sqrt(np.sum((positions - geometric_center)**2, axis=1)))


def get_maximum_distance(positions):
    '''Compute the maximum distance between any two points in a 3-dimensional
    point cloud. This is equivalent to the "size" criterion used when imposing
    a certain (pair) cutoff criterion during construction of a set of clusters.

    Parameters
    ----------
    positions : list of 3-dimensional vectors
        positions of points in cloud

    Returns
    -------
    float
        geometric size of point cloud
    '''
    if len(positions) == 0:
        return 0.0
    size = 0.0
    for pt1 in positions[:-1]:
        for pt2 in positions[1:]:
            size = max(size, np.linalg.norm(pt1 - pt2))
    return size


def find_pos_in_array(pos, pos_array, dist_tol=1e-5):
    '''Return index of an entry specified by value in a list or an array.

    Parameters
    ----------
    pos : list/numpy array
        target value
    pos_array : list of lists/numpy arrays
        list/array to search
    dist_tol : float
        tolerance imposed during testing

    Returns
    -------
    int
        index of matching entry in pos_array; None if no match has been found
    '''

    diff = np.abs(pos_array - pos).sum(axis=1)
    ind = np.argmin(diff)
    if diff[ind] < dist_tol:
        return ind
    else:
        print('Could not find pos in array')
        return None


def symbolize_fc(fc, tol=1e-10):
    '''Carry out a symbolic symmetrization of a force constant tensor.

    Parameters
    ----------
    fc : numpy array
        force constant tensor
    tol : float
        tolerance used to decide whether two elements are identical

    Returns
    -------
    ndarray
        symbolic representation of force constant matrix
    '''

    fc_int = np.round(fc / tol).astype(int)

    fc_chars = np.empty(fc_int.shape, dtype=object).flatten()
    all_chars = ascii_lowercase + ascii_uppercase
    lookup_chars = {}
    for i, val in enumerate(fc_int.flatten()):
        if val == 0:
            fc_chars[i] = 0
        elif val in lookup_chars.keys():
            fc_chars[i] = lookup_chars[val]
        elif -val in lookup_chars.keys():
            fc_chars[i] = '-{:}'.format(lookup_chars[-val])
        else:
            lookup_chars[val] = all_chars[len(lookup_chars.keys())]
            fc_chars[i] = lookup_chars[val]
    return fc_chars.reshape(fc_int.shape)


def get_permuted_fcs(cluster, fc):
    '''Generate all permutations of cluster and their force constant given a
    single cluster and its force constant.

    Parameters
    ----------
    cluster : tuple
        tuple of ints
    fc : numpy array
        force constant for cluster

    Returns
    -------
    dict
        dict with keys corresponding to clusters and values to their force
        constant
    '''
    fc_dict = {}
    for perm_cluster in set(permutations(cluster)):
        inv_perm = np.argsort(np.argsort(perm_cluster))
        fc_perm = fc.transpose(inv_perm)
        fc_dict[perm_cluster] = fc_perm
    return fc_dict


def fcdict_to_arrays(fc_dict):
    '''Convert sparse force constant dictionary to full arrays padded with
    zeros.

    This method is *not* recommended for higher order force constants and very
    large supercells

    Parameters
    ----------
    fc_dict : dict
        force constants

    Returns
    -------
    dict
        dict with keys corresponding to orders and values to full sized numpy
        arrays with shapes (N, N, 3, 3), (N, N, N, 3, 3, 3) and so on.
    '''

    Natoms = np.max([atom for cluster in fc_dict.keys() for atom in cluster])+1
    fc_array_dict = {order: np.zeros((Natoms,)*order + (3,)*order)
                     for order in np.unique([len(cluster)
                                             for cluster in fc_dict.keys()])}

    for cluster, fc in fc_dict.items():
        if list(cluster) != sorted(cluster):
            raise ValueError('Found unsorted cluster {}'.format(cluster))
        order = len(cluster)
        for cluster_perm, fc_perm in get_permuted_fcs(cluster, fc).items():
            fc_array_dict[order][cluster_perm] = fc_perm

    return fc_array_dict


def fcarray_to_dict(fc_array, cut_tol=1e-8):
    '''Convert a force constant from array to dictionary format.

    Parameters
    ----------
    fc_array : array
        force constant array for one order
    cut_tol : float
        tolerance for which force constants to keep in dict

    Returns
    -------
    dict
        sparse dictionary with keys corresponding to clusters and values to the
        respective force constant
    '''

    fc_dict = {}
    Natoms = fc_array.shape[0]
    order = len(fc_array.shape) // 2
    assert fc_array.shape == (Natoms,)*order + (3,)*order

    for cluster in product(*[range(Natoms)]*order):
        if np.linalg.norm(fc_array[cluster]) > cut_tol:
            if cluster == tuple(sorted(cluster)):
                fc_dict[cluster] = fc_array[cluster]
    return fc_dict
