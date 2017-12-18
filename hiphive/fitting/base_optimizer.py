'''
BaseOptimizer serves as base for all optimizers in HiPhive
'''

import numpy as np
from collections import OrderedDict
from hiphive.fitting.tools import compute_rmse
from hiphive.fitting.fit_methods import fit_least_squares, fit_lasso, \
    fit_bayesian_ridge, fit_ardr


fit_methods = OrderedDict([
    ('least-squares', fit_least_squares),
    ('lasso', fit_lasso),
    ('bayesian-ridge', fit_bayesian_ridge),
    ('ardr', fit_ardr),
    ])


class BaseOptimizer:
    ''' BaseOptimizer class

    Serves as base for all Optimizers solving  Ax = y

    Attributes
    ----------
    _A : numpy array
        fit matrix
    _y : numpy array
        target values
    _optimizer_function : function
        optimizer function to be called when training

    '''

    def __init__(self, fit_data, fit_method, seed):
        ''' BaseOptimizer init

        Parameters
        ----------
        fit_data : tuple
            tuple of A and y
        fit_method : fit_methods
            describing what fit method to use
        seed : int
            random seed to be used for random processes
        '''
        if fit_method not in fit_methods.keys():
            raise ValueError('Fit method not available')

        if fit_data[0].shape[0] != fit_data[1].shape[0]:
            raise ValueError('Invalid fit data, shape did not match')

        self._A, self._y = fit_data
        self._fit_method = fit_method
        self._seed = seed
        self._optimizer_function = fit_methods[self.fit_method]
        self._fit_results = {'parameters': None}

    def compute_rmse(self, A, y):
        ''' Comptues root mean square error for A, y with fitted parameters

        Parameters
        ----------
        A : numpy array
            matrix
        y : numpu array
            target values

        Returns
        -------
        float
            root mean squared error
        '''
        return compute_rmse(A, self.parameters, y)

    def predict(self, A):
        ''' Predict values for A

        Parameters
        ----------
        A : numpy array
            matrix

        Returns
        -------
        array
            prediction for each row in A
        '''
        return np.dot(A, self.parameters)

    def contribution(self, A):
        ''' computes the average contribution from each column (parameter)

        Parameters
        ----------
        A : numpy array
            matrix

        Returns
        -------
        array
            average contribution from each column
        '''
        return np.mean(np.abs(np.multiply(A, self.parameters)), axis=0)

    def get_info(self):
        ''' Get a dict containing all information about optimizer '''
        info = dict()
        info['parameters'] = self.parameters
        info['fit_method'] = self.fit_method
        info['Nrows'] = self.Nrows
        info['Ncols'] = self.Ncols
        return info

    def __str__(self):
        s = []
        s.append('Fit method : {}'.format(self.fit_method))
        s.append('Nrows, Ncols : ({}, {})'.format(self.Nrows, self.Ncols))
        return '\n'.join(s)

    def __repr__(self):
        return(str(self))

    @property
    def fit_method(self):
        ''' str : Fit method name '''
        return self._fit_method

    @property
    def parameters(self):
        ''' np.ndarry : Copy of the parameters '''
        if self.fit_results['parameters'] is None:
            return None
        else:
            return self.fit_results['parameters'].copy()

    @property
    def Nrows(self):
        ''' int : Number of rows in the A matrix '''
        return self._A.shape[0]

    @property
    def Ncols(self):
        ''' int : Number of columns in the A matrix '''
        return self._A.shape[1]

    @property
    def seed(self):
        ''' int : Random seed '''
        return self._seed

    @property
    def fit_results(self):
        ''' dict : Dictionary containing results obtained from fitting '''
        return self._fit_results
