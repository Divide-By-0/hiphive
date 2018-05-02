import numpy as np
import unittest

from hiphive.fitting.tools import compute_rmse, compute_correlation_matrix


class TestFittingTools(unittest.TestCase):
    """
    Unittest class for tools module.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def test_compute_rmse(self):
        """
        Test compute_rmse
        """
        y_target = np.array([10, 20, 30])
        y_predicted = np.array([11, 22, 33])
        rmse_target = np.sqrt(14/3)
        self.assertEqual(rmse_target, compute_rmse(y_predicted, y_target))

    def test_compute_correlation_matrix(self):
        """
        Test compute_correlation_matrix
        """

        v0 = np.array([1, 1, 1])
        v1 = np.array([1, 1, -2])
        v2 = np.array([-1, -1, -1])

        A = np.array([v0, v1, v2])
        n_rows = len(A)
        C = compute_correlation_matrix(A)

        # check that correlation matrix is symmetric
        for i in range(n_rows):
            for j in range(n_rows):
                self.assertAlmostEqual(C[i][j], C[j][i])

        # check diagonal elements are zero
        for i in range(n_rows):
            self.assertAlmostEqual(C[i][i], 0)

        # check v0-v1 and v1-v2 correlations are zero
        self.assertAlmostEqual(C[0][1], 0)
        self.assertAlmostEqual(C[2][1], 0)

        # check v0-v2 correlation is minus one
        self.assertAlmostEqual(C[0][2], -1)


if __name__ == '__main__':
    unittest.main()
