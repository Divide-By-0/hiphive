import numpy as np
from ase.io import read

from hiphive import HiPhive
from hiphive import ForceConstantPotential
from hiphive.io.phonopy import read_phonopy_fc2_hdf5, read_phonopy_fc3_hdf5


# parameters
cutoffs = [5.0, 5.0]

# run hiphive
rattled_configs = read('rattled-configurations.xyz@:')
fcp = ForceConstantPotential(rattled_configs[0], cutoffs)
hp = HiPhive(fcp, rattled_configs)

fit_info = hp.train()

# compare fcs
atoms_phono3py = read('phono3py_calculation/SPOSCAR')
fc2_phono3py = read_phonopy_fc2_hdf5('phono3py_calculation/fc2.hdf5')
fc3_phono3py = read_phonopy_fc3_hdf5('phono3py_calculation/fc3.hdf5')

fc_dict = hp.get_force_constants(atoms_phono3py, format='arrays')
fc2_hiphive = fc_dict[2]
fc3_hiphive = fc_dict[3]


fc2_error = np.linalg.norm(fc2_phono3py - fc2_hiphive) / np.linalg.norm(fc2_phono3py)
fc3_error = np.linalg.norm(fc3_phono3py - fc3_hiphive) / np.linalg.norm(fc3_phono3py)

print('FC2 relative error {}'.format(fc2_error))
print('FC3 relative error {}'.format(fc3_error))
