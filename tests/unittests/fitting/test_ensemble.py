import numpy as np
import unittest

from hiphive.fitting import EnsembleOptimizer


class TestEnsemble(unittest.TestCase):
    """
    Unittest class for EnsembleOptimizer.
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

    def test_run_ensemble(self):
        """
        Test _run_ensemble.
        """
        eopt = EnsembleOptimizer((self.A, self.y))
        self.assertIsNone(eopt._parameter_vectors)
        self.assertIsNone(eopt._training_set_list)
        self.assertIsNone(eopt._test_set_list)
        self.assertIsNone(eopt._rmse_training_ensemble)
        self.assertIsNone(eopt._rmse_test_ensemble)
        eopt._run_ensemble()
        self.assertIsNotNone(eopt._parameter_vectors)
        self.assertIsNotNone(eopt._training_set_list)
        self.assertIsNotNone(eopt._test_set_list)
        self.assertIsNotNone(eopt._rmse_training_ensemble)
        self.assertIsNotNone(eopt._rmse_test_ensemble)

    def test_construct_final_model(self):
        """
        Test construct final model.
        """
        eopt = EnsembleOptimizer((self.A, self.y))
        self.assertIsNone(eopt.parameters)
        self.assertIsNone(eopt._parameters_std)
        eopt._run_ensemble()
        eopt._construct_final_model()
        self.assertIsNotNone(eopt.parameters)
        self.assertIsNotNone(eopt._parameters_std)

    def test_get_errors(self):
        """
        Test get_errors.
        """
        ensemble_size = 50
        eopt = EnsembleOptimizer((self.A, self.y), ensemble_size=ensemble_size)
        eopt.train()
        error_matrix = eopt.get_errors()
        self.assertEqual(error_matrix.shape, (self.n_rows, ensemble_size))

    def test_summary_property(self):
        """
        Test summary property
        """

        # without having trained
        opt = EnsembleOptimizer((self.A, self.y))
        self.assertIsInstance(opt.summary, dict)

        # with having trained
        opt.train()
        self.assertIsInstance(opt.summary, dict)

    def test_repr(self):
        """
        Test repr dunder
        """
        opt = EnsembleOptimizer((self.A, self.y))
        self.assertIsInstance(repr(opt), str)


if __name__ == '__main__':
    unittest.main()
