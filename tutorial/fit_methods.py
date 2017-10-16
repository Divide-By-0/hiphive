from hiphive import HiPhive, ForceConstantPotential
from hiphive.fitting import fit_methods
from ase.build import bulk
from ase.io import read
import numpy as np
import json
from collections import OrderedDict
# End import

# Start setup
print('\nSet up force constant potential for fitting')
prim = bulk('Al')
fcp = ForceConstantPotential(prim, [6.0, 4.1, 4.1])
hp = HiPhive(fcp)
# pick the first two configurations obtained by "rattling"
for k in range(6, 8):
    atoms = read('reference-data/training-configurations.xyz', k)
    hp.add_structure(atoms)
hp.update_fit_data()
M, f = hp.get_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
# End setup

# Start training
data = {}
functions = OrderedDict()
functions['least-squares'] = fit_methods.fit_least_squares
functions['Bayesian ridge regression'] = fit_methods.fit_bayesian_ridge
functions['LASSO'] = fit_methods.fit_lasso
functions['ARDR'] = fit_methods.fit_ardr
for method in functions:
    print('\nTrain parameters using {}'.format(method))
    data[method] = []
    np.random.seed(42)
    nmax = int(len(M) / 2)
    for ntrain in range(10, nmax, 10):
        deltas = []
        npars = []
        for k in range(10):
            # pick a subset of the rows corresponding to the first structure
            # for training
            training_set = np.random.choice(range(0, nmax), ntrain,
                                            replace=False)
            a = functions[method](M[training_set], f[training_set])
            hp.set_irreducible_parameters(a)
            # validate the model by comparison with the target forces for the
            # second structure
            f_validation = f[nmax:]
            M_validation = M[nmax:]
            f_prediction = np.dot(M_validation, a)
            delta = np.std(f_prediction - f_validation)
            deltas.append(delta)
            npar = np.sum(np.abs(a) > 1e-5)
            npars.append(npar)
            print('method/ntrain/delta/npar: {} {} {} {}'.format(method,
                                                                 ntrain,
                                                                 delta, npar))
        data[method].append((ntrain, np.average(deltas),
                             np.std(deltas), np.average(npars), len(deltas)))

        with open('data.fit_methods', 'w') as fp:
            json.dump(data, fp)
# End training
