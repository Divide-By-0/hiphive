import numpy as np
from ase.io import read
from itertools import product

from hiphive import StructureContainer
from hiphive.fitting import Optimizer
from hiphive import ForceConstantPotential
from hiphive.io.phonopy import read_phonopy_fc2, read_phonopy_fc3
from hiphive.core.utilities import symbolize_force_constant

atoms_phono3py = read('phono3py_calculation/SPOSCAR')
fc2_phono3py = read_phonopy_fc2('phono3py_calculation/fc2.hdf5')
fc3_phono3py = read_phonopy_fc3('phono3py_calculation/fc3.hdf5')


# Train model
sc3 = StructureContainer.load_from_file('sc3.pickle')
opt = Optimizer(sc3.get_fit_data())
opt.train()
fcp = ForceConstantPotential(sc3._cs, opt.parameters)
fcs = fcp.get_force_constants(atoms_phono3py)

# Error
fc2_error = np.linalg.norm(fc2_phono3py - fcs.get_fc_array(order=2)) \
            / np.linalg.norm(fc2_phono3py)
fc3_error = np.linalg.norm(fc3_phono3py - fcs.get_fc_array(order=3)) \
            / np.linalg.norm(fc3_phono3py)
print('    FC2 relative error {}'.format(fc2_error))
print('    FC3 relative error {}'.format(fc3_error))


# Symmetry check second order
N = len(atoms_phono3py)
for pair in product(*[range(N)]*2):
    fc_pair_phono3py = fc2_phono3py[pair]
    fc_pair_hiphive = fcs[pair]
    if np.linalg.norm(fc_pair_phono3py) < 1e-5:
        continue

    fc_symbolic_1 = symbolize_force_constant(fc_pair_phono3py)
    fc_symbolic_2 = symbolize_force_constant(fc_pair_hiphive)

    assert np.all(fc_symbolic_1 == fc_symbolic_2), pair

# Symmetry check third order
N = len(atoms_phono3py)
for triplet in product(*[range(N)]*3):
    fc_triplet_phono3py = fc3_phono3py[triplet]
    fc_triplet_hiphive = fcs[triplet]
    if np.linalg.norm(fc_triplet_phono3py) < 1e-3:
        continue

    fc_symbolic_1 = symbolize_force_constant(fc_triplet_phono3py)
    fc_symbolic_2 = symbolize_force_constant(fc_triplet_hiphive)

    assert np.all(fc_symbolic_1 == fc_symbolic_2), triplet
