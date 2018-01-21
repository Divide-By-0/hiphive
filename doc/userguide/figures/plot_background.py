from __future__ import print_function, division
import matplotlib.pyplot as plt
import numpy as np
import json
from collections import Counter
from ase.build import bulk
from hiphive import ClusterSpace

__figurefile__ = 'background.svg'

# catalog the number of parameters for each cutoff radius in a force constant
# potential
accuracy = 1e-4
if True:  #  False:
    prim = bulk('Al')
    cutoffs = [12.0, 9.0, 9.0, 7.0]
    #cutoffs = [12.0, 8.0]
    bkpfile = 'aluminum-{}.hp'.format('-'.join(['{:.1f}'.format(c)
                                                for c in cutoffs]))
    try:
        cs = ClusterSpace.load(bkpfile)
        print('Loaded cluster space from file.')
    except:
        print('Generating from scratch...')
        cs = ClusterSpace(prim, cutoffs)
        cs.save(bkpfile)
    data = {}
    for orbit in cs.get_orbit_data():
        size = orbit['maximum-distance']
        size = float(int(size / accuracy + 0.5)) * accuracy
        order = orbit['order']
        nparams = len(orbit['parameter-indices'])
        if order not in data:
            data[order] = Counter()
        data[order][size] += nparams
    with open('data.parameters-vs-size', 'w') as fp:
        json.dump(data, fp)

# load data from file
with open('data.parameters-vs-size', 'r') as fp:
    data = json.load(fp)
# necessary since json requires keys to be strings
newdata = {}
for order in data:
    if order not in newdata:
        newdata[int(order)] = {}
    for size, value in data[order].items():
        newdata[int(order)][float(size)] = int(value)
data = newdata

# plot the number of parameters as a function of cutoff radius
wdt = 4.0
ratio = 0.8
symbols = ['o', 's', '^', 'v']
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

plt.figure()
fig, ax = plt.subplots()
fig.set_size_inches(wdt, ratio*wdt)
for lab, sym, col in zip(data, symbols, colors):
    series = []
    for key, val in sorted(data[lab].items()):
        series.append([key, val])
    series = np.transpose(series)
    print(lab, series)
    ax.semilogy(series[0], np.cumsum(series[1]),
                color=col, marker=sym, label=lab)
ax.set_xlabel(r'Cutoff radius (A)')
ax.set_ylabel(r'Number of parameters')
ax.legend(title='order')
plt.tight_layout()
plt.savefig(__figurefile__)
