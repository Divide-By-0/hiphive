import numpy as np
from string import ascii_lowercase, ascii_uppercase


def get_geometrical_radius(positions):
    """ Computes the geometrical size, of a list of points in 3D, which is
    defined as the average distance to the geometric center. """

    geometric_center = np.array([np.mean(positions[:, i]) for i in range(3)])
    return np.mean(np.sqrt(np.sum((positions - geometric_center)**2, axis=1)))


def find_pos_in_array(pos, pos_array, dist_tol=1e-5):
    """ Returns index of pos in pos_array """

    diff = np.abs(pos_array-pos).sum(axis=1)
    ind = np.argmin(diff)
    if diff[ind] < dist_tol:
        return ind
    else:
        print('Could not find pos in array')
        return None


def symmetrize_fc(fc, tol=1e-10):
    """ Makes a symbolic symmetrization of a fc """

    fc_int = np.round(fc/tol).astype(int)

    fc_chars = np.empty(fc_int.shape, dtype=object).flatten()
    all_chars = ascii_lowercase + ascii_uppercase
    lookup_chars = {}
    for i, val in enumerate(fc_int.flatten()):
        if val == 0:
            fc_chars[i] = 0
        elif val in lookup_chars.keys():
            fc_chars[i] = lookup_chars[val]
        elif -val in lookup_chars.keys():
            fc_chars[i] = '-%s' % lookup_chars[-val]
        else:
            lookup_chars[val] = all_chars[len(lookup_chars.keys())]
            fc_chars[i] = lookup_chars[val]
    return fc_chars.reshape(fc_int.shape)
