from hiphive import HiPhive, ForceConstantPotential, ForceConstantModel
from hiphive.io.phonopy import read_phonopy_fc2_hdf5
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


def _show_orbits(self, verbosity=1):
    import numpy as np
    for orbit in sorted(self.get_orbits(), key=lambda k: k['size']):
        print('  order: {}'.format(orbit['order']), end='')
        print('  size: {:.3f}'.format(orbit['size']), end='')
        print('  prototype: {:}'.format(orbit['prototype']), end='')
        print('  trace: {:}'.format(np.trace(orbit['fc'])), end='')
        print('')


HiPhive.show_orbits = _show_orbits
# End functions

# Start setup
print('Set up force constant potential')
# Set up a primitive cell of Al
prim = bulk('Al')
# Include second-order force constant terms up to a distance of 6.0 A
cutoffs = [6.0]
# Set up force constant potential and HiPhive object
fcp = ForceConstantPotential(prim, cutoffs)
hp = HiPhive(fcp)
# End setup

# Start training
print('\nTrain force constant potential')
# Add reference data for fitting
atoms = read('reference-data/training-configurations.xyz', 0)
hp.add_structure(atoms)
# Generate fit matrices
hp.update_fit_data()
# ... and carry out the training
hp.train()
# End training

# Start show_fcs
print('\nShow force constant tensors')
hp.show_orbits(verbosity=2)
# End show_fcs

# Start comparison_phonopy
print('\nCompare with values from phonopy')
atoms_phonopy = read('reference-data/SPOSCAR.phonopy')
fc2_phonopy = read_phonopy_fc2_hdf5('reference-data/fc2_phonopy.hdf5')
fc2_hiphive = hp.get_force_constants(atoms_phonopy, format='arrays')[2]
rel_error = np.linalg.norm(fc2_hiphive-fc2_phonopy)/np.linalg.norm(fc2_phonopy)
print('Relative error {}'.format(rel_error))

np.set_printoptions(precision=5, suppress=True)
for pair in [(0, 0), (0, 10), (0, 72)]:
    print('')
    print('HiPhive: {}\n{}'.format(pair, fc2_hiphive[pair]))
    print('phonopy: {}\n{}'.format(pair, fc2_phonopy[pair]))
# End comparison_phonopy
