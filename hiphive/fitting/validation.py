'''
Optimizer with cross validation score
'''

import numpy as np
from sklearn.model_selection import KFold, ShuffleSplit
from hiphive.fitting.base_optimizer import BaseOptimizer
from hiphive.fitting import Optimizer
from hiphive.fitting.tools import ScatterData


validation_methods = {
    'k-fold': KFold,
    'shuffle-split': ShuffleSplit,
}


class CrossValidationEstimator(BaseOptimizer):
    ''' Optimizer with cross validation '''

    def __init__(self, fit_data, fit_method='least-squares',
                 validation_method='k-fold', n_splits=10, **kwargs):

        BaseOptimizer.__init__(self, fit_data, fit_method)

        if validation_method not in validation_methods.keys():
            raise ValueError('Validation method not available')
        self._validation_method = validation_method
        self._n_splits = n_splits

        # data set splitting object
        self._splitter = validation_methods[validation_method](
            n_splits=self._n_splits, **kwargs)

    def run(self):
        ''' Computes cross-validation and final fit'''

        self._validate()
        self._train()

    def _validate(self):
        ''' Run validation '''

        validation_scatter_data = ScatterData([], [])
        rmse_train_split = []
        rmse_validation = []
        for train_rows, test_rows in self._splitter.split(self._A):

            # split data
            A_train = self._A[train_rows, :]
            y_train = self._y[train_rows]
            A_test = self._A[test_rows, :]
            y_test = self._y[test_rows]

            # train with train set
            opt = Optimizer((A_train, y_train), self.fit_method, train_fraction=1.0)
            opt.train()

            rmse_train_split.append(opt.compute_rmse(A_train, y_train))
            rmse_validation.append(opt.compute_rmse(A_test, y_test))

            validation_scatter_data.target.extend(y_test)
            validation_scatter_data.predicted.extend(opt.predict(A_test))

        self._rmse_train_split = np.array(rmse_train_split)
        self._rmse_validation = np.array(rmse_validation)
        self.validation_scatter_data = validation_scatter_data

    def _train(self):
        ''' Train the final model '''
        opt = Optimizer((self._A, self._y), self.fit_method, train_fraction=1.0)
        opt.train()
        self._parameters = opt.parameters
        self._rmse_train_final = opt.compute_rmse(self._A, self._y)
        self.train_scatter_data = ScatterData(self._y, self.predict(self._A))

    @property
    def rmse_train_final(self):
        return self._rmse_train_final

    @property
    def rmse_train(self):
        return self._rmse_train_split

    @property
    def rmse_validation(self):
        return self._rmse_validation

    @property
    def validation_score(self):
        return np.mean(self._rmse_validation)
