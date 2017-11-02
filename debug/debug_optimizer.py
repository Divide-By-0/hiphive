import numpy as np
from hiphive.fitting import Optimizer

N, M = 100, 50

A = np.random.uniform(0.0, 1.0, (N, M))
y = np.random.uniform(0.0, 1.0, (N,))

opt = Optimizer((A, y))
opt.train()
