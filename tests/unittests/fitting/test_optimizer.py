import numpy as np
import unittest

from hiphive.fitting import Optimizer



class TestOptimizer(unittest.TestCase):
    """
    Unittest class for Optimizer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.n_rows = 400
        self.n_cols = 100

        # setup dummy linear problem data
        self.A = np.random.normal(0, 1, (self.n_rows, self.n_cols))
        self.x = np.random.normal(0, 5, (self.n_cols, ))
        self.noise = np.random.normal(0, 0.1, (self.n_rows, ))
        self.y = np.dot(self.A, self.x) + self.noise

    def setUp(self):
        pass



if __name__ == '__main__':
    unittest.main()
