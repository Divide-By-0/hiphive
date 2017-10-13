from hiphive import (HiPhive, ForceConstantPotential, ForceConstantModel)
from hiphive.io.phonopy import read_phonopy_fc2_hdf5
from hiphive.fitting import fit_methods
from ase.build import bulk
from ase.io import read
import numpy as np
import json
from collections import OrderedDict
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

# Start prepare_comparison
atoms_phonopy = read('reference-data/SPOSCAR.phonopy')
fc2_phonopy = read_phonopy_fc2_hdf5('reference-data/fc2_phonopy.hdf5')
# End prepare_comparison

# Start setup
print('\nSet up force constant potential for fitting')
prim = bulk('Al')
fcp = ForceConstantPotential(prim, [6.0, 4.1, 4.1])
hp = HiPhive(fcp)
# pick the first configuration obtained by "rattling"
atoms = read('reference-data/training-configurations.xyz', 1)
hp.add_structure(atoms)
hp.update_fit_data()
M, f = hp.get_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
# End setup

# Start training
data = {}
functions = OrderedDict()
functions['least-squares'] = fit_methods.fit_L2
functions['Bayesian-ridge-regression'] = fit_methods.fit_bayesian_ridge
functions['LASSO'] = fit_methods.fit_lasso
functions['ARDR'] = fit_methods.fit_ardr
for method in functions:
    print('\nTrain parameters using {}'.format(method))
    data[method] = []
    np.random.seed = 42
    for ntrain in range(20, len(M), 20):
        selection = np.random.randint(0, len(M), size=ntrain)
        a = functions[method](M[selection], f[selection])
        hp.set_irreducible_parameters(a)
        fc2_hiphive = hp.get_force_constants(atoms_phonopy, format='arrays')[2]
        delta = np.linalg.norm(fc2_hiphive - fc2_phonopy)
        delta /= np.linalg.norm(fc2_phonopy)
        data['least-squares'].append((ntrain, delta))
        print(' method/ntrain/delta: {} {} {}'.format(method, ntrain, delta))

        with open('data.fit_methods', 'w') as fp:
            json.dump(data, fp)
# End training
