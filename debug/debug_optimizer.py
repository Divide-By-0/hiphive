import numpy as np
from hiphive.fitting import Optimizer

N, M = 100, 50

A = np.random.uniform(0.0, 1.0, (N, M))
y = np.random.uniform(0.0, 1.0, (N,))

opt = Optimizer((A, y), fit_method='lasso', alpha=0.001, train_fraction=1.0)
opt.train()
