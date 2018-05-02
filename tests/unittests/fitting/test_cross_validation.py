import numpy as np
import unittest

from hiphive.fitting import CrossValidationEstimator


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
