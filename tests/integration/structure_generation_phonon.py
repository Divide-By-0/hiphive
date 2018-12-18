"""
Test that phonon rattle works well using a force constant matrix (fc2)
constructed from an EMT calculator
"""

import numpy as np

from ase.build import bulk
from ase.calculators.emt import EMT
from hiphive import ClusterSpace, StructureContainer, ForceConstantPotential
from hiphive.fitting import Optimizer
from hiphive.utilities import get_displacements
from hiphive.structure_generation import generate_phonon_rattled_structures


def check_structure_displacements(atoms_ideal, atoms, max_disp, cell_tol):
    assert np.all(atoms_ideal.numbers == atoms.numbers)
    assert np.linalg.norm(atoms_ideal.cell - atoms.cell) < cell_tol
    disps = get_displacements(atoms, atoms_ideal)

    disps = np.linalg.norm(disps, axis=1)
    assert np.max(disps) < max_disp


# setup
n_structs = 10
T = 1000
max_disp = 1.0
cell_tol = 1e-8
atoms_ideal = bulk('Ni').repeat(5)
calc = EMT()

# compute fc2
cs = ClusterSpace(atoms_ideal, [6.0])
atoms_rattle = atoms_ideal.copy()
atoms_rattle.rattle(0.01)
atoms_rattle.set_calculator(calc)
disps = get_displacements(atoms_rattle, atoms_ideal)
forces = atoms_rattle.get_forces()
atoms_rattle.positions = atoms_ideal.get_positions()
atoms_rattle.new_array('displacements', disps)
atoms_rattle.new_array('forces', forces)
sc = StructureContainer(cs)
sc.add_structure(atoms_rattle)
opt = Optimizer(sc.get_fit_data())
opt.train()
fcp = ForceConstantPotential(cs, opt.parameters)
fc2 = fcp.get_force_constants(atoms_ideal).get_fc_array(order=2, format='ase')


# check rattle structures
structures = generate_phonon_rattled_structures(atoms_ideal, fc2, n_structs, T)
for atoms in structures:
    check_structure_displacements(atoms_ideal, atoms, max_disp, cell_tol)
