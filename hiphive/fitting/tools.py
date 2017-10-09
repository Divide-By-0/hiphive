'''
Collection of tools for managing and analysisng linear models

Todo:
Rename this file
'''
import numpy as np


def shuffle_data(M, f, seed=42):
    '''Shuffle fit matrix and target vector f.

    Parameters
    ----------
    M : numpy array
        fit matrix to be shuffled
    f : list / numpy vector
        target vector

    Returns
    -------
    tuple of two arrays
        the first array corresponds to the fit matrix and the second to the
        target vector

    Todo:
    Maybe default behaviour should be to seed with something new
    '''
    np.random.seed(seed)
    row_inds = np.arange(M.shape[0])
    np.random.shuffle(row_inds)
    M = M[row_inds, :]
    f = f[row_inds]
    return M, f


def split_data(M, f, fraction=0.7):
    ''' Splits fit matrix and target vector into two sets.

    Parameters
    -----------
    M : numpy array
        fit matrix to be shuffled
    f : list / numpy vector
        target vector
    fraction : float
        fraction of M.shape[0] goes into set 1

    Returns
    -------
    tuple of four arrays
        M1, f1, M2, f2

    '''
    Nsplit = int(0.7 * M.shape[0])
    M1, M2 = M[:Nsplit, :], M[Nsplit:, :]
    f1, f2 = f[:Nsplit], f[Nsplit:]

    return M1, f1, M2, f2
