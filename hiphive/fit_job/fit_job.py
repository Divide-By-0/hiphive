import numpy as np
from hiphive.trainstation.fit_methods import fit_least_squares
from sklearn.model_selection import ShuffleSplit


fit_methods = {
    'least-squares': fit_least_squares,
    'lasso': fit_least_squares
}


class Optimizer:
    '''
    FitJob class for Ax = y fits
    '''

    def __init__(self, fit_data, method='least-squares'):
        assert method in fit_methods.keys(), 'Fit_method not available'

        self._A, self._y = fit_data
        self._Nrows = self._A.shape[0]
        self._Ncols = self._A.shape[1]
        self._method = method
        self._optimizer = fit_methods[self.method]
        self._parameters = None

    def train(self, train_fraction=0.75, test_fraction=0.75, seed=42):
        ''' Training '''
        rs = ShuffleSplit(n_splits=1, train_size=train_fraction,
                          test_size=test_fraction, random_state=seed)
        train_rows, test_rows = list(rs.split(self._A))[0]

        A_train, y_train = self._A[train_rows, :], self._y[train_rows]
        A_test, y_test = self._A[test_rows, :], self._y[test_rows]

        self._parameters = self.optimizer(A_train, y_train)

    @property
    def method(self):
        return self._method

    @property
    def parameters(self):
        return self._parameters
