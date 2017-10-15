from __future__ import print_function, division
import matplotlib.pyplot as plt
import json
import numpy as np

__figurefile__ = 'fcp_advanced.svg'

wdt = 4.0
ratio = 0.8
col = 'tab:blue'

with open('data.fcp_advanced') as fp:
    data = json.load(fp)

plt.figure()
fig, ax = plt.subplots()
fig.set_size_inches(wdt, ratio*wdt)
series = np.array(sorted(data)).T
ax.semilogy(series[0], series[1], color=col)
ax.errorbar(series[0], series[1], yerr=series[2],
            color=col, fmt='o', capsize=4.0,
            label='least squares')
ax.set_ylim([0.01, 2.0])
ax.set_xlabel(r'Number of rows in training set')
ax.set_ylabel(r'RMSE over validation set (eV/A)')
ax.legend()
plt.tight_layout()
plt.savefig(__figurefile__)
