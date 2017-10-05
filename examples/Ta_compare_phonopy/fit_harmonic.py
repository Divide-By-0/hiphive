import numpy as np
from ase.io import read
from itertools import product

from hiphive import ForceConstantPotential, HiPhive
from hiphive.fitting.fit_methods import fit_L2
from hiphive.core.utilities import fcdict_to_arrays, symbolize_fc
from hiphive.io.phonopy import read_phonopy_fc2_hdf5

# atoms
cutoffs = [4.9]
atoms = read('../structures/Ta_rattled_0.01.extxyz')

# setup hiPhive
fcp = ForceConstantPotential(atoms, cutoffs)
hp = HiPhive(fcp)
hp.add_structure(atoms)

# fit
hp.update_fit_data()
hp.train()

# get fitted FCs for desired atoms
atoms_phonopy = read('SPOSCAR_phonopy')
fc2_hiphive = hp.get_force_constants(atoms_phonopy, format='arrays')[2]

# read phonopy force constants and compare
fc2_phonopy = read_phonopy_fc2_hdf5('fc2_phonopy.hdf5')

# Error
print('Relative error', np.linalg.norm(fc2_hiphive - fc2_phonopy)/np.linalg.norm(fc2_phonopy))

# Compare symmetry of individual force constants
for pair in product(range(len(atoms_phonopy)), range(len(atoms_phonopy))):
    fc_hiphive_symbolic = symbolize_fc(fc2_hiphive[pair])
    fc_phonopy_symbolic = symbolize_fc(fc2_phonopy[pair])
    assert np.all(fc_hiphive_symbolic == fc_phonopy_symbolic), 'FC sym error in pair ' + str(pair)
print('No symmetry error found')
