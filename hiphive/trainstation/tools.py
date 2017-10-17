'''
Collection of tools for managing and analysisng linear models

Todo:
Rename this file
Consider what we actually want here, some functions are fairly basic and maybe
unncessary.
'''
import numpy as np
from hiphive.trainstation.fit_methods import fit_least_squares


def serial_linear_model_fit(M2, M3, f2, f3, split):
    ''' Conducts serial fitting over different fit matrices

    Parameters
    ----------

    Todo
    ----
    Extend to a more general function
    Unclear what á user would actually like to input into this function
    '''
    assert M2.shape[1] == M3.shape[1]
    a2 = fit_least_squares(M2[:, :split], f2)

    f3_diff = f3 - np.dot(M3[:, :split], a2)
    a3 = fit_least_squares(M3[:, split:], f3_diff)

    a = np.hstack((a2, a3))
    return a


def shuffle_data(M, f, seed=42):
    '''Shuffle fit matrix and target vector f.

    Parameters
    ----------
    M : numpy array
        fit matrix to be shuffled
    f : list / numpy vector
        target vector to be shuffled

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


def split_data(M, f, fraction):
    ''' Splits fit matrix and target vector into two sets.

    Parameters
    -----------
    M : numpy array
        fit matrix to be split
    f : list / numpy vector
        target vector to be split
    fraction : float
        fraction of M.shape[0] goes into set 1

    Returns
    -------
    tuple of four arrays
        M1, f1, M2, f2

    '''
    Nsplit = int(fraction * M.shape[0])
    M1, M2 = M[:Nsplit, :], M[Nsplit:, :]
    f1, f2 = f[:Nsplit], f[Nsplit:]

    return M1, f1, M2, f2


def compute_errors(M, a, f_target):
    ''' Computes mean absolute error and root mean squared error for a linear
     model.

    Computes error between f_predicted and f_target, where
    f_predicted = dot(M, a).

    M : numpy array
        fit matrix
    a : list / numpy vector
        parameters
    f : list / numpy vector
        target vector

    Returns
    -------
    tuple of floats
        Mean absolute error, Root mean squared error

    '''
    assert M.shape[0] == f_target.shape[0]
    if M.shape[0] == 0:
        return np.nan, np.nan

    delta_f = np.dot(M, a) - f_target
    MAE = np.mean(np.abs(delta_f))
    RMSE = np.sqrt(np.mean(delta_f**2))
    return MAE, RMSE
