from __future__ import print_function, division
import matplotlib.pyplot as plt
import json
import numpy as np

__figurefile1__ = 'fit_methods1.svg'
__figurefile2__ = 'fit_methods2.svg'

hgt = 3.6
symbols = ['o', 's', '^', 'v']
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

with open('data.fit_methods') as fp:
    data = json.load(fp)

plt.figure()
fig, ax = plt.subplots()
fig.set_size_inches(1.2 * hgt, hgt)
for lab, sym, col in zip(sorted(data), symbols, colors):
    series = np.array(sorted(data[lab])).T
    ax.semilogy(series[0], series[1], color=col)
    ax.errorbar(series[0], series[1], yerr=series[2],
                color=col, fmt='o', capsize=4.0, marker=sym, label=lab)
ax.set_ylim([0.01, 2])
ax.set_xlabel(r'Number of rows in training set')
ax.set_ylabel(r'RMSE over validation set (eV/Å)')
ax.legend()
plt.tight_layout()
plt.savefig(__figurefile1__)

plt.figure()
fig, ax = plt.subplots()
fig.set_size_inches(1.2 * hgt, hgt)
for lab, sym, col in zip(sorted(data), symbols, colors):
    series = np.array(sorted(data[lab])).T
    ax.plot(series[0], series[3], color=col, marker=sym, label=lab)
ax.set_ylim([-19, 125])
ax.set_xlabel(r'Number of rows in training set')
ax.set_ylabel(r'Number of parameters > 1e-5')
ax.legend()
plt.tight_layout()
plt.savefig(__figurefile2__)
