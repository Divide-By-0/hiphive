from hiphive import HiPhive, ForceConstantPotential
from hiphive.io.phonopy import read_phonopy_fc2_hdf5
from ase.build import bulk
from ase.io import read
import numpy as np
# End import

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
hp.print_orbit_data()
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
