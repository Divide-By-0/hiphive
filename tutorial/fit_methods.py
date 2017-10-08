from hiphive import (HiPhive, ForceConstantPotential, ForceConstantModel)
from hiphive.io.phonopy import read_phonopy_fc2_hdf5
from hiphive.fitting import fit_methods
from ase.build import bulk
from ase.io import read
import numpy as np
# End import


# Start functions
def _get_orbits(self):
    atoms = bulk('Al', cubic=True).repeat(3)
    fcm = ForceConstantModel(atoms, fcp)
    fcm.parameters = self.get_parameters()
    return fcm.get_data()
HiPhive.get_orbits = _get_orbits


def _summarize_orbits(self):
    for orbit in sorted(self.get_orbits(), key=lambda k: k['size']):
        print('  order: {}'.format(orbit['order']), end='')
        print('  size: {:.3f}'.format(orbit['size']), end='')
        print('  prototype: {:}'.format(orbit['prototype']), end='')
        print('  det: {:}'.format(np.trace(orbit['fc'])), end='')
        print('')
HiPhive.summarize_orbits = _summarize_orbits
# End functions

# Start prepare_comparison_phonopy
atoms_phonopy = read('reference-data/SPOSCAR.phonopy')
fc2_phonopy = read_phonopy_fc2_hdf5('reference-data/fc2_phonopy.hdf5')
# End prepare_comparison_phonopy

# Start setup
print('\nSet up force constant potential for fitting')
prim = bulk('Al')
fcp = ForceConstantPotential(prim, [6.0, 4.1, 4.1])
hp = HiPhive(fcp)
atoms = read('reference-data/training-configurations.xyz', 0)
hp.add_structure(atoms)
hp.update_fit_data()
# End setup


# Start least_squares
print('\nFit parameters using least squares')
hp.train('least-squares')
hp.summarize_orbits()
fc2_hiphive = hp.get_force_constants(atoms_phonopy, format='arrays')[2]
rel_error = np.linalg.norm(fc2_hiphive - fc2_phonopy)
rel_error /= np.linalg.norm(fc2_phonopy)
print('Relative error {}'.format(rel_error))
# End least_squares

# Start lasso
print('\nFit parameters using LASSO')
M, f = hp.get_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
rel_errors = {}
for k in range(10, len(M), 10):
    a = fit_methods.fit_lasso(M[:k], f[:k])
    hp.set_irreducible_parameters(a)
    hp.summarize_orbits()
    fc2_hiphive = hp.get_force_constants(atoms_phonopy, format='arrays')[2]
    rel_error = np.linalg.norm(fc2_hiphive - fc2_phonopy)
    rel_error /= np.linalg.norm(fc2_phonopy)
    rel_errors[k] = rel_error
    print('Relative error {}  {} rows in M (LASSO)'.format(rel_error, k))
print('Overview LASSO')
for k, r in sorted(rel_errors.items()):
    print('{:4} {:9.4f}'.format(k, r))
# End lasso

# Start brr
print('\nFit parameters using Bayesian ridge regression')
M, f = hp.get_fit_data()
rel_errors = {}
for k in range(10, len(M), 10):
    a = fit_methods.fit_bayesian_ridge(M[:k], f[:k])
    hp.set_irreducible_parameters(a)
    hp.summarize_orbits()
    fc2_hiphive = hp.get_force_constants(atoms_phonopy, format='arrays')[2]
    rel_error = np.linalg.norm(fc2_hiphive - fc2_phonopy)
    rel_error /= np.linalg.norm(fc2_phonopy)
    rel_errors[k] = rel_error
    print('Relative error {} {} rows in M (BRR))'.format(rel_error, k))
print('Overview Bayesian ridge regression')
for k, r in sorted(rel_errors.items()):
    print('{:4} {:9.4f}'.format(k, r))
# End brr
