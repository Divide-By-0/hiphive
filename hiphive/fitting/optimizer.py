'''
Optimizer
'''
import numpy as np
from hiphive.fitting.fit_methods import fit_least_squares, fit_lasso, \
    fit_bayesian_ridge, fit_ardr
from hiphive.fitting.tools import compute_errors
from sklearn.model_selection import train_test_split


fit_methods = {
    'least-squares': fit_least_squares,
    'lasso': fit_lasso,
    'bayesian-ridge': fit_bayesian_ridge,
    'ardr': fit_ardr
}


class Optimizer:
    '''
    FitJob class for Ax = y fit
    '''

    def __init__(self, fit_data, fit_method='least-squares',
                 train_fraction=1.0, test_fraction=None, seed=42, **kwargs):

        if fit_method not in fit_methods.keys():
            raise ValueError('Fit method not available')
        if test_fraction is None:
            test_fraction = 1.0 - train_fraction
        if 1.0 - train_fraction - test_fraction < 0.0:
            raise ValueError('Invalid train and test fractions')

        self._A, self._y = fit_data
        self._fit_method = fit_method
        self._optimizer_function = fit_methods[self.fit_method]

        self._train_fraction = train_fraction
        self._test_fraction = test_fraction

        self._seed = seed

        # These attributes will be assigned during fitting
        self._parameters = None
        self._errors = None
        self._kwargs = kwargs

        # setup train and test rows
        self._set_rows()
        self._validating = not self.test_rows.shape[0] == 0

    def train(self):
        ''' Training '''

        # split dataset
        A_train = self._A[self.train_rows, :]
        y_train = self._y[self.train_rows]

        # perform training and errors
        self._parameters = self._optimizer_function(A_train, y_train,
                                                    **self._kwargs)
        MAE_train, RMSE_train = compute_errors(A_train, self.x, y_train)
        self._errors = {'MAE-train': MAE_train, 'RMSE-train': RMSE_train}

        # perform validation
        if self._validating:
            A_test = self._A[self.test_rows, :]
            y_test = self._y[self.test_rows]
            MAE_test, RMSE_test = compute_errors(A_test, self.x, y_test)
            self._errors['MAE-test'] = MAE_test
            self._errors['RMSE-test'] = RMSE_test

    def _set_rows(self):
        ''' Sets train and test rows '''

        if abs(1.0 - self.train_fraction) < 1e-8:
            train_rows = np.arange(self._A.shape[0])
            test_rows = None
        else:
            train_rows, test_rows = train_test_split(
                np.arange(self._A.shape[0]), train_size=self.train_fraction,
                test_size=self.test_fraction, random_state=self.seed)

        self._train_rows = train_rows
        self._test_rows = test_rows

    @property
    def fit_method(self):
        return self._fit_method

    @property
    def x(self):
        return self._parameters.copy()

    @property
    def errors(self):
        return self._errors

    @property
    def seed(self):
        return self._seed

    @property
    def train_rows(self):
        return self._train_rows

    @property
    def test_rows(self):
        return self._test_rows

    @property
    def train_fraction(self):
        return self._train_fraction

    @property
    def test_fraction(self):
        return self._test_fraction

    @property
    def train_size(self):
        return len(self._train_rows)

    @property
    def test_size(self):
        return len(self._test_rows)
