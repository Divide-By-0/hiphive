'''
Collection of tools for managing and analysisng linear models

Todo:
Rename this file
Consider what we actually want here, some functions are fairly basic and maybe
unncessary.
'''
import numpy as np
from collections import namedtuple


ScatterData = namedtuple('ScatterData', ['target', 'predicted'])


def compute_rmse(M, a, f_target):
    ''' Computes root mean squared error for a linear model.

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
    float
        Root mean squared error

    '''
    assert M.shape[0] == f_target.shape[0]
    if M.shape[0] == 0:
        return np.nan, np.nan

    delta_f = np.dot(M, a) - f_target
    RMSE = np.sqrt(np.mean(delta_f**2))
    return RMSE


def compute_mae(M, a, f_target):
    ''' Computes mean absolute error for a linear model.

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
    float
        Mean absolute error

    '''
    assert M.shape[0] == f_target.shape[0]
    if M.shape[0] == 0:
        return np.nan, np.nan

    delta_f = np.dot(M, a) - f_target
    MAE = np.mean(np.abs(delta_f))
    return MAE
