import numpy as np
from ase.io import read

from hiphive import ForceConstantPotential, FitJob, ForceConstantModel
from hiphive.fitting.fit_methods import fit_L2
from hiphive.core.utilities import fcdict_to_arrays, symbolize_fc
from hiphive.io.phonopy import read_phonopy_fc2_hdf5

# atoms
cutoffs = [4.9]
atoms = read('../structures/Ta_rattled_0.01.extxyz')

# setup hiPhive
fcp = ForceConstantPotential(atoms, cutoffs)
fitjob = FitJob(fcp)
fitjob.add_structure(atoms)

# fit
fitjob.update_fit_data()
M, f = fitjob.get_all_fit_data()
irr_params = fit_L2(M, f)
fitjob.set_irreducible_parameters(irr_params)
params = fitjob.get_parameters()

# get FCS for desired atoms
atoms_phonopy = read('SPOSCAR_phonopy')
fcm = ForceConstantModel(atoms_phonopy, fcp)
fcm.parameters = params
fc2_dict = fcm.get_forceconstants()
fc2_hiphive = fcdict_to_arrays(fc2_dict)[2]

# read phonopy force constants and compare
fc2_phonopy = read_phonopy_fc2_hdf5('fc2_phonopy.hdf5')
print('Relative error', np.linalg.norm(fc2_hiphive - fc2_phonopy)/np.linalg.norm(fc2_phonopy))

# Compare symmetry of individual force constants
for pair in fc2_dict.keys():
    fc_hiphive_symbolic = symbolize_fc(fc2_hiphive[pair])
    fc_phonopy_symbolic = symbolize_fc(fc2_phonopy[pair])
    assert np.all(fc_hiphive_symbolic == fc_phonopy_symbolic), 'FC sym error in pair ' + str(pair)
print('No symmetry error found')
