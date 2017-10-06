import numpy as np
from string import ascii_lowercase, ascii_uppercase
from itertools import permutations, product


def get_geometrical_radius(positions):
    '''Compute the geometrical size of a 3-dimensional point cloud. The
    geometrical size is defined as the average distance to the geometric
    center.

    Parameters
    ----------
    positions : list of 3-dimensional vectors

    Returns
    -------
    float
        geometric size of point cloud
    '''
    geometric_center = np.array([np.mean(positions[:, i]) for i in range(3)])
    return np.mean(np.sqrt(np.sum((positions - geometric_center)**2, axis=1)))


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
        assert list(cluster) == sorted(cluster), 'Found unsorted cluster'
        order = len(cluster)

        for perm_cluster in set(permutations(cluster)):
            inv_perm = np.argsort(np.argsort(perm_cluster))
            fc_perm = fc.transpose(inv_perm)
            fc_array_dict[order][perm_cluster] = fc_perm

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
        dictionary with keys corresponding to clusters and values to the
        respective force constant
    '''

    fc_dict = {}
    Natoms = fc_array.shape[0]
    assert fc_array.shape == (Natoms, Natoms, Natoms, 3, 3, 3)

    for triplet in product(*[range(Natoms)]*3):
        if np.linalg.norm(fc_array[triplet]) > cut_tol:
            fc_dict[triplet] = fc_array[triplet]

    return fc_dict
