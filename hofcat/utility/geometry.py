import numpy as np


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
