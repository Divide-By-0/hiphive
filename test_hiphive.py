import numpy as np
from ase.io import read
from ase.build import bulk
from ase.calculators.emt import EMT
from itertools import product

from hiphive import ForceConstantPotential, HiPhive
from hiphive.io.phonopy import read_phonopy_fc2_hdf5
from hiphive.core.utilities import symbolize_fc


# Parameters
cutoffs = [4.9]

# Setup supercells
atoms = bulk('Al', cubic=True).repeat(3)
calc = EMT()

atoms2 = atoms.copy()
atoms2.set_calculator(calc)
atoms2.rattle(0.03)
atoms2.new_array('forces', atoms2.get_forces())
atoms2.new_array('displacements', atoms2.positions - atoms.get_positions())
atoms2.positions = atoms.get_positions()
atoms2.calc = None


# Setup HiPhive
fcp = ForceConstantPotential(atoms, cutoffs)
hp = HiPhive(fcp)

hp.add_structure(atoms2, user_tag='atoms2')
hp.add_structure(atoms2, user_tag='rattled-atoms')
hp.add_structure(atoms2, compute_fit_matrix=False)

# train model
info = hp.train(training_structures=[0], validation_structures=[1])


hp.print_structures()
hp.print_orbit_data()
hp.print_summary()
