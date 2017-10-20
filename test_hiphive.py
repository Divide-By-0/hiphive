import numpy as np
from ase.io import read
from itertools import product

from hiphive import ForceConstantPotential, HiPhive
from hiphive.io.phonopy import read_phonopy_fc2_hdf5
from hiphive.core.utilities import symbolize_fc


# Parameters
cutoffs = [4.9]

# Read supercells
atoms = read('examples/structures/Ta_rattled_0.01.extxyz')
atoms2 = atoms.copy()
atoms2.new_array('forces', 1.05 * atoms.get_forces())

# Setup HiPhive
fcp = ForceConstantPotential(atoms, cutoffs)
hp = HiPhive(fcp)

hp.add_structure(atoms2, user_tag='atoms2')
hp.add_structure(atoms, user_tag='rattled-atoms')
hp.add_structure(atoms, compute_fit_matrix=False)

# train model
info = hp.train(training_structures=[0], validation_structures=[1])

# compare fcs
atoms_phonopy = read('examples/Ta_compare_phonopy/SPOSCAR_phonopy')
fname = 'examples/Ta_compare_phonopy/fc2_phonopy.hdf5'
fc2_phonopy = read_phonopy_fc2_hdf5(fname)
fcs = hp.get_force_constants(atoms_phonopy)

rel_error = np.linalg.norm(fcs.get_fc_array(order=2) - fc2_phonopy) \
            / np.linalg.norm(fc2_phonopy)
print('Relative error {}'.format(rel_error))

# Compare symmetry of individual force constants
for pair in product(range(len(atoms_phonopy)), range(len(atoms_phonopy))):
    fc_hiphive_symbolic = symbolize_fc(fcs[pair])
    fc_phonopy_symbolic = symbolize_fc(fc2_phonopy[pair])
    assert np.all(fc_hiphive_symbolic == fc_phonopy_symbolic), \
        'FC sym error in pair ' + str(pair)
print('No symmetry error found')

hp.print_structures()
hp.print_orbit_data()
