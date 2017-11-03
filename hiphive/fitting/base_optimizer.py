'''
BaseOptimizer serves as base for all optimizers in HiPhive
'''
import numpy as np

from hiphive.fitting.tools import compute_rmse
from hiphive.fitting.fit_methods import fit_least_squares, fit_lasso, \
    fit_bayesian_ridge, fit_ardr


fit_methods = {
    'least-squares': fit_least_squares,
    'lasso': fit_lasso,
    'bayesian-ridge': fit_bayesian_ridge,
    'ardr': fit_ardr
}


class BaseOptimizer:
    ''' BaseOptimizer class '''

    def __init__(self, fit_data, fit_method):

        if fit_method not in fit_methods.keys():
            raise ValueError('Fit method not available')

        if fit_data[0].shape[0] != fit_data[1].shape[0]:
            raise ValueError('Invalid fit data, shape did not match')

        self._A, self._y = fit_data
        self._Nrows = self._A.shape[0]
        self._Ncols = self._A.shape[1]
        self._fit_method = fit_method
        self._optimizer_function = fit_methods[self.fit_method]
        self._parameters = None

    def compute_rmse(self, A, y):
        ''' Comptues error for new data  A, y '''
        return compute_rmse(A, self.parameters, y)

    def predict(self, A):
        ''' Predict values for A '''
        return np.dot(A, self.parameters)

    def get_info(self):
        info = dict()
        info['parameters'] = self.parameters
        info['fit_method'] = self.fit_method
        info['Nrows'] = self.Nrows
        info['Ncols'] = self.Ncols
        return info

    @property
    def fit_method(self):
        return self._fit_method

    @property
    def parameters(self):
        return self._parameters.copy()

    @property
    def Nrows(self):
        return self._A.shape[0]

    @property
    def Ncols(self):
        return self._A.shape[1]
