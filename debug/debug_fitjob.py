import numpy as np
from hiphive.fit_job import FitJob

N, M = 100, 50

A = np.random.uniform(0.0, 1.0, (N, M))
y = np.random.uniform(0.0, 1.0, (N,))

fj = FitJob((A, y))
fj.train()
