import numpy as np


def get_geometrical_radius(positions):
    """ Computes the geometrical size, of a list of points in 3D, which is
    defined as the average distance to the geometric center. """

    geometric_center = np.array([np.mean(positions[:, i]) for i in range(3)])
    return np.mean(np.sqrt(np.sum((positions - geometric_center)**2, axis=1)))
