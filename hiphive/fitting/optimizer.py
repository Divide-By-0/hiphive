'''
Optimizer
'''
import numpy as np
from hiphive.fitting.tools import compute_rmse
from sklearn.model_selection import train_test_split
from hiphive.fitting.tools import ScatterData
from hiphive.fitting.base_optimizer import BaseOptimizer


class Optimizer(BaseOptimizer):
    '''
    Optimizer for single Ax = y fit
    '''

    def __init__(self, fit_data, fit_method='least-squares',
                 train_fraction=0.75, test_fraction=None, seed=42, **kwargs):

        BaseOptimizer.__init__(self, fit_data, fit_method)

        self._train_fraction = train_fraction
        self._test_fraction = test_fraction
        self._seed = seed
        self._kwargs = kwargs

        # will be populate once running train
        self._rmse_train = None
        self._rmse_test = None
        self.train_scatter_data = None
        self.test_scatter_data = None

        # setup train and test rows
        self._set_rows()

    def train(self):
        ''' Training '''
        print('{s:-^{n}}'.format(s='Training', n=45))

        # select training data
        A_train = self._A[self.train_rows, :]
        y_train = self._y[self.train_rows]

        # perform training
        print('Fit Method {}, N_params {}'.format(self.fit_method, self.Ncols))
        print('Train size {}, Test size {} '.format(self.train_size, self.test_size))

        self._parameters = self._optimizer_function(A_train, y_train,
                                                    **self._kwargs)
        self._rmse_train = self.compute_rmse(A_train, y_train)
        self.train_scatter_data = ScatterData(y_train, self.predict(A_train))
        print('Train RMSE  {:5.5f}'.format(self.rmse_train))

        # perform validation
        if self.test_rows is not None:
            A_test = self._A[self.test_rows, :]
            y_test = self._y[self.test_rows]
            self._rmse_test = self.compute_rmse(A_test, y_test)
            self.test_scatter_data = ScatterData(y_test, self.predict(A_test))
            print('Test  RMSE  {:5.5f}'.format(self.rmse_test))
        else:
            self._rmse_test = None
            self.test_scatter_data = None
            print('Test  RMSE  NaN')
        print('{s:-^{n}}'.format(s='Done', n=45))

    def _set_rows(self):
        ''' Sets train and test rows '''

        if abs(1.0 - self.train_fraction) < 1e-8:
            train_rows = np.arange(self._A.shape[0])
            test_rows = None
        else:
            train_rows, test_rows = train_test_split(
                np.arange(self._A.shape[0]), train_size=self.train_fraction,
                test_size=self.test_fraction, random_state=self.seed)
            if len(train_rows) == 0:
                raise ValueError('No training rows was selected from fit_data')
            if len(test_rows) == 0:
                test_rows = None

        self._train_rows = train_rows
        self._test_rows = test_rows

    def get_info(self):
        return BaseOptimizer.get_info(self)

    @property
    def rmse_train(self):
        return self._rmse_train

    @property
    def rmse_test(self):
        return self._rmse_test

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
        return len(self.train_rows)

    @property
    def test_size(self):
        if self.test_rows is None:
            return 0
        return len(self.test_rows)
