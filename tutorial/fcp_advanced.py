from hiphive import HiPhive, ForceConstantPotential
from hiphive.fitting import fit_methods
from ase.build import bulk
from ase.io import read
import numpy as np
import json
# End import

# Start preparations
print('\nPreparations')
np.set_printoptions(precision=5, suppress=True)
prim = bulk('Al')
# set up fourth order model
fcp = ForceConstantPotential(prim, [6.0, 4.1, 4.1])
hp = HiPhive(fcp)
# add first rattled structure (with sig=0.10)
atoms = read('reference-data/training-configurations.xyz', 6)
hp.add_structure(atoms)
# End preparations

# Start basic training
print('\nTraining with everything')
hp.update_fit_data()
M, f = hp.get_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
# Separator basic training
a = fit_methods.fit_least_squares(M, f)
hp.set_irreducible_parameters(a)
# print FC tensor information to stdout
print('\nShow force constant tensors')
hp.print_orbit_data()
# End basic training

# Start convergence study
# add a second rattled structure (with sig=0.10) to be used for validation
atoms = read('reference-data/training-configurations.xyz', 7)
hp.add_structure(atoms)
# update fit matrix
hp.update_fit_data()
M, f = hp.get_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
# initialize randon number generator
np.random.seed(42)
nmax = int(len(M) / 2)
data_convergence = []
data_forces = {}
# loop over training set sizes
for ntrain in range(10, nmax, 10):
    # repeat training at a given size a couple of times to gather statistics
    deltas = []
    for k in range(10):
        # pick a subset of the rows corresponding to the first structure for
        # training
        training_set = np.random.choice(range(0, nmax), ntrain, replace=False)
        a = fit_methods.fit_least_squares(M[training_set], f[training_set])
        hp.set_irreducible_parameters(a)
        # validate the model by comparison with the target forces for the
        # second structure
        f_validation = f[nmax:]
        M_validation = M[nmax:]
        f_prediction = np.dot(M_validation, a)
        data_forces[ntrain] = np.array([f_validation, f_prediction]).tolist()
        # calculate the l2-norm of the difference between prediction and
        # validation (=root mean square error/RMSE)
        delta = np.std(f_prediction - f_validation)
        deltas.append(delta)
    print(' ntrain/rmse: {} {} {} {}'.format(ntrain, np.average(deltas),
                                             np.std(deltas), len(deltas)))
    data_convergence.append((ntrain, np.average(deltas),
                             np.std(deltas), len(deltas)))
    # write data to file
    with open('data.fcp_advanced_convergence', 'w') as fp:
        json.dump(data_convergence, fp)
    with open('data.fcp_advanced_forces', 'w') as fp:
        json.dump(data_forces, fp)
# End convergence study
