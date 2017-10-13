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

# Start reference_data
# Load training structures
training_structures = read('reference-data/training-configurations.xyz', ':')
# Load phonopy reference data
atoms_phonopy = read('reference-data/SPOSCAR.phonopy')
fc2_phonopy = read_phonopy_fc2_hdf5('reference-data/fc2_phonopy.hdf5')
np.set_printoptions(precision=5, suppress=True)
# End reference_data

# Start training_harmonic
print('\nTrain force constant potential: 2nd order')
scores_2 = []
for k, atoms in enumerate(training_structures[:5], start=1):
    print('Structure #{}'.format(k))
    prim = bulk('Al')
    fcp = ForceConstantPotential(prim, [6.0])
    hp = HiPhive(fcp)
    hp.add_structure(atoms)  # Add reference data for fitting
    hp.update_fit_data()     # Generate fit matrices
    hp.train()               # Carry out the training
    hp.show_orbits()         # Show FCs
    fc2 = hp.get_force_constants(atoms_phonopy, format='arrays')[2]
    rel_error = np.linalg.norm(fc2 - fc2_phonopy) / np.linalg.norm(fc2_phonopy)
    print('Relative error wrt phonopy: {}'.format(rel_error))
    scores_2.append(rel_error)
print('Relative errors: {}'.format(scores_2))
# End training_harmonic

# Start training_thirdorder
print('\nTrain force constant potential: 2nd and 3rd order')
scores_23 = []
for k, atoms in enumerate(training_structures[:5], start=1):
    print('Structure #{}'.format(k))
    prim = bulk('Al')
    fcp = ForceConstantPotential(prim, [6.0, 4.1])
    hp = HiPhive(fcp)
    hp.add_structure(atoms)  # Add reference data for fitting
    hp.update_fit_data()     # Generate fit matrices
    hp.train()               # Carry out the training
    hp.show_orbits()         # Show FCs
    fc2 = hp.get_force_constants(atoms_phonopy, format='arrays')[2]
    rel_error = np.linalg.norm(fc2 - fc2_phonopy) / np.linalg.norm(fc2_phonopy)
    print('Relative error wrt phonopy: {}'.format(rel_error))
    scores_23.append(rel_error)
print('Relative errors: {}'.format(scores_23))
# End training_thirdorder

# Start training_fourthorder
print('\nTrain force constant potential: 2nd, 3rd, and 4th order')
scores_234 = []
for k, atoms in enumerate(training_structures[:5], start=1):
    print('Structure #{}'.format(k))
    prim = bulk('Al')
    fcp = ForceConstantPotential(prim, [6.0, 4.1, 4.1])
    hp = HiPhive(fcp)
    hp.add_structure(atoms)  # Add reference data for fitting
    hp.update_fit_data()     # Generate fit matrices
    hp.train()               # Carry out the training
    hp.show_orbits()         # Show FCs
    fc2 = hp.get_force_constants(atoms_phonopy, format='arrays')[2]
    rel_error = np.linalg.norm(fc2 - fc2_phonopy) / np.linalg.norm(fc2_phonopy)
    print('Relative error wrt phonopy: {}'.format(rel_error))
    scores_234.append(rel_error)
print('Relative errors: {}'.format(scores_234))
# End training_fourthorder

# Start compare_results
for res in zip(scores_2, scores_23, scores_234):
    print((3*' {:8.5f}').format(*res))
# End compare_results
