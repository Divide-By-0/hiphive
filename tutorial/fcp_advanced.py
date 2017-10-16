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
# add first rattled structure
atoms = read('reference-data/training-configurations.xyz', 1)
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
# add a second rattled structure to be used for validation
atoms = read('reference-data/training-configurations.xyz', 2)
hp.add_structure(atoms)
# update fit matrix
hp.update_fit_data()
M, f = hp.get_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
# initialize randon number generator
np.random.seed = 42
n2 = int(len(M) / 2)
data = []
# loop over training set sizes
for ntrain in range(10, n2, 10):
    # repeat training at a given size a couple of times to gather statistics
    deltas = []
    for k in range(10):
        # pick a subset of the rows corresponding to the first structure for
        # training
        training_set = np.random.randint(0, n2, size=ntrain)
        a = fit_methods.fit_least_squares(M[training_set], f[training_set])
        hp.set_irreducible_parameters(a)
        # validate the model by comparison with the target forces for the
        # second structure
        f_validation = f[n2:]
        M_validation = M[n2:]
        f_prediction = np.dot(M_validation, a)
        # calculate the l2-norm of the difference between prediction and
        # validation (=root mean square error/RMSE)
        delta = np.linalg.norm(f_prediction - f_validation)
        deltas.append(delta)
    print(' ntrain/rmse: {} {} {} {}'.format(ntrain, np.average(deltas),
                                             np.std(deltas), len(deltas)))
    data.append((ntrain, np.average(deltas), np.std(deltas), len(deltas)))
    # write data to file
    with open('data.fcp_advanced', 'w') as fp:
        json.dump(data, fp)
# End convergence study
