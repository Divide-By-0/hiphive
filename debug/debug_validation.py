import numpy as np
from hiphive.fitting import CrossValidationEstimator

N, M = 100, 50

A = np.random.uniform(0.0, 1.0, (N, M))
y = np.random.uniform(0.0, 1.0, (N,))

validation = CrossValidationEstimator((A, y), n_splits=5)
validation.run()
