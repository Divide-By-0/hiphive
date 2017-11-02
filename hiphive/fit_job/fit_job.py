from hiphive.fit_job.fit_methods import fit_least_squares, fit_lasso, \
    fit_bayesian_ridge, fit_ardr
from hiphive.fit_job.tools import compute_errors
from sklearn.model_selection import train_test_split


fit_methods = {
    'least-squares': fit_least_squares,
    'lasso': fit_lasso,
    'fit_bayesian_ridge': fit_bayesian_ridge,
    'fit_ardr': fit_ardr
}


class Optimizer:
    '''
    FitJob class for Ax = y fit
    '''

    def __init__(self, fit_data, method='least-squares', train_fraction=0.75,
                 test_fraction=0.25):

        assert method in fit_methods.keys(), 'Fit_method not available'
        assert 1.0-train_fraction-test_fraction >= 0.0

        self._A, self._y = fit_data
        self._method = method
        self._optimizer_function = fit_methods[self.method]

        self._train_fraction = train_fraction
        self._test_fraction = test_fraction

        # These attributes will be assigned during fitting
        self._parameters = None
        self._errors = None

    def train(self, seed=42):
        ''' Training '''
        self._seed = seed
        train_rows, test_rows = train_test_split(
            self.train_fraction, self.test.fraction, random_state=seed)

        A_train, y_train = self._A[train_rows, :], self._y[train_rows]
        A_test, y_test = self._A[test_rows, :], self._y[test_rows]

        self._parameters = self._optimizer_function(A_train, y_train)
        MAE_train, RMSE_train = compute_errors(A_train, self.x, y_train)
        MAE_test, RMSE_test = compute_errors(A_test, self.x, y_test)

        self._errors = {'MAE-train': MAE_train, 'RMSE_train': RMSE_train,
                        'MAE-test': MAE_test, 'RMSE_test': RMSE_test}

    @property
    def method(self):
        return self._method

    @property
    def x(self):
        return self._parameters

    @property
    def errors(self):
        return self._errors

    @property
    def train_fraction(self):
        return self._train_fraction

    @property
    def test_fraction(self):
        return self._test_fraction

    @property
    def shape(self):
        return self._A.shape
