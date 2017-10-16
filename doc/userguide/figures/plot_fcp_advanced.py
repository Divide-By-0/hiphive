from __future__ import print_function, division
import matplotlib.pyplot as plt
import json
import numpy as np

__figurefile1__ = 'fcp_advanced1.svg'
__figurefile2__ = 'fcp_advanced2.svg'
__figurefile3__ = 'fcp_advanced3.svg'

hgt = 3.6
symbols = ['o', 's', '^', 'v']
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
sizes = [50, 100, 200]

with open('data.fcp_advanced_convergence') as fp:
    data = json.load(fp)
plt.figure()
fig, ax = plt.subplots()
fig.set_size_inches(1.2 * hgt, hgt)
series = np.array(sorted(data)).T
iset = 3
ax.semilogy(series[0], series[1], color=colors[iset])
ax.errorbar(series[0], series[1], yerr=series[2],
            color=colors[iset], fmt=symbols[iset], capsize=4.0,
            label='least squares')
ax.set_ylim([0.01, 2])
ax.set_xlabel(r'Number of rows in training set')
ax.set_ylabel(r'RMSE over validation set (eV/Å)')
ax.legend()
plt.tight_layout()
plt.savefig(__figurefile1__)


with open('data.fcp_advanced_forces') as fp:
    data = json.load(fp)
plt.figure()
fig, ax = plt.subplots()
fig.set_size_inches(1.1 * hgt, hgt)
m = 4
ax.plot([-m, m], [-m, m], color='tab:gray')
for lab, sym, col in zip(sizes, symbols, colors):
    series = np.array(data['{}'.format(lab)])
    ax.plot(series[0], series[1],
            color=col, marker=sym, linestyle='None', label=lab, markersize=2.5)
plt.axis('equal')
m = 1.3
ax.set_xlim([-m, m])
ax.set_ylim([-m, m])
ax.set_xlabel(r'Target force component (eV/Å)')
ax.set_ylabel(r'Predicted force component (eV/Å)')
plt.legend(title='ntrain')
plt.tight_layout()
plt.savefig(__figurefile2__)


plt.figure()
fig, ax = plt.subplots()
fig.set_size_inches(1.1 * hgt, hgt)
m = 4
ax.plot([-m, m], [0, 0], color='tab:gray')
for lab, sym, col in zip(sizes, symbols, colors):
    series = np.array(data['{}'.format(lab)])
    ax.semilogy(series[0], np.abs(series[1] - series[0]),
                color=col, marker=sym, linestyle='None',
                label=lab, markersize=2.5)
m = 1.3
ax.set_xlim([-m, m])
ax.set_xlabel(r'Target force component (eV/Å)')
ax.set_ylabel(r'Error (eV/Å)')
plt.legend(title='ntrain')
plt.tight_layout()
plt.savefig(__figurefile3__)
