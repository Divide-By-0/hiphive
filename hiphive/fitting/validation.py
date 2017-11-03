'''
Optimizer with cross validation score
'''
import numpy as np
from sklearn.model_selection import KFold, ShuffleSplit
from hiphive.fitting import Optimizer
from hiphive.fitting.tools import ScatterData


validation_methods = {
    'k-fold': KFold,
    'shuffle-split': ShuffleSplit,
}


class CrossValidationEstimator:
    ''' Optimizer with cross validation '''

    def __init__(self, fit_data, fit_method='least-squares',
                 validation_method='k-fold', n_splits=10, **kwargs):

        self._A, self._y = fit_data
        self._Nrows = self._A.shape[0]
        self._Ncols = self._A.shape[1]
        self._fit_method = fit_method
        self._validation_method = validation_method

        # data set splitting object
        self._splitter = validation_methods[validation_method](
            n_splits=n_splits, **kwargs)

    def run(self):
        ''' Computes cross-validation and final fit'''

        self._validate()
        self._train()

    def _validate(self):
        ''' Run validation '''

        validation_scatter_data = ScatterData([], [])
        self._rmse_train_split = []
        self._rmse_validation = []
        for train_rows, test_rows in self._splitter.split(self._A):

            # split data
            A_train = self._A[train_rows, :]
            y_train = self._y[train_rows]
            A_test = self._A[test_rows, :]
            y_test = self._y[test_rows]

            # train with train set
            opt = Optimizer((A_train, y_train), self.fit_method, train_fraction=1.0)
            opt.train()

            self._rmse_train_split.append(opt.compute_rmse(A_train, y_train))
            self._rmse_validation.append(opt.compute_rmse(A_test, y_test))

            validation_scatter_data.target.extend(y_test)
            validation_scatter_data.predicted.extend(opt.predict(A_test))

        self.validation_scatter_data = validation_scatter_data

    def _train(self):
        ''' Train the final model '''
        opt = Optimizer((self._A, self._y), self.fit_method, train_fraction=1.0)
        opt.train()
        self._parameters = opt.parameters

    @property
    def fit_method(self):
        return self._fit_method

    @property
    def parameters(self):
        return self._parameters

