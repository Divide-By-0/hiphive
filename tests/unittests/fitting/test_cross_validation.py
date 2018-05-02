import numpy as np
import unittest

from hiphive.fitting import CrossValidationEstimator
from hiphive.fitting.cross_validation import validation_methods


class TestCrossValidationEstimator(unittest.TestCase):
    """
    Unittest class for CrossValidationEstimator.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.n_rows = 400
        self.n_cols = 100
        self.tol = 1.0 / self.n_rows
        self.float_tol = 1e-10

        # setup dummy linear problem data
        self.A = np.random.normal(0, 1, (self.n_rows, self.n_cols))
        self.x = np.random.normal(0, 5, (self.n_cols, ))
        self.noise = np.random.normal(0, 0.1, (self.n_rows, ))
        self.y = np.dot(self.A, self.x) + self.noise

    def test_init(self):
        """
        Test initializing CrossValidationEstimator.
        """

        # assert valid cv-method
        with self.assertRaises(ValueError):
            CrossValidationEstimator((self.A, self.y), validation_method='asd')

    def test_set_kwargs(self):
        """
        Test set_kwargs
        """
        kwargs = dict(value1=1.0, value2=2.0, value3='3')

        # test with k-fold
        for validation_method in validation_methods.keys():
            cve = CrossValidationEstimator((self.A, self.y),
                                           validation_method=validation_method)
            cve._set_kwargs(kwargs)
            self.assertDictEqual(cve._fit_kwargs, kwargs)

    def test_train(self):
        """
        Test train
        """
        cve = CrossValidationEstimator((self.A, self.y))
        self.assertIsNone(cve.parameters)
        self.assertIsNone(cve._rmse_train_final)
        cve.train()
        self.assertIsNotNone(cve.parameters)
        self.assertIsNotNone(cve._rmse_train_final)

    def test_validate(self):
        """
        Test validate
        """
        for validation_method in validation_methods:
            cve = CrossValidationEstimator((self.A, self.y),
                                           validation_method=validation_method)
            self.assertIsNone(cve._rmse_train_splits)
            self.assertIsNone(cve._rmse_valid_splits)
            self.assertIsNone(cve.training_scatter_data)
            self.assertIsNone(cve.validation_scatter_data)
            cve.validate()
            self.assertIsNotNone(cve._rmse_train_splits)
            self.assertIsNotNone(cve._rmse_valid_splits)
            self.assertIsNotNone(cve.training_scatter_data)
            self.assertIsNotNone(cve.validation_scatter_data)

    def test_summary_property(self):
        """
        Test summary property
        """

        # without having trained
        opt = CrossValidationEstimator((self.A, self.y))
        self.assertIsInstance(opt.summary, dict)

        # with having trained
        opt.train()
        self.assertIsInstance(opt.summary, dict)

    def test_repr(self):
        """
        Test repr dunder
        """
        opt = CrossValidationEstimator((self.A, self.y))
        self.assertIsInstance(repr(opt), str)


if __name__ == '__main__':
    unittest.main()
