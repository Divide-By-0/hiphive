import os
import numpy as np
from ase.io import write, read
from ase.build import bulk
from hiphive.structure_generation import generate_rattled_structures
from lammps_tools.ase_calculators import get_single_calculator


# Parameters
# ----------------------

a0 = 5.4323356555
dim = 3
rattle_amplitude = 0.02
number_of_structures = 5
potential_file = 'Si.tersoff'
calc = get_single_calculator(potential_file, 'Si', 'tersoff',
                             pair_coeff_tag='Si(B)')
primitive_fname = 'structures/POSCAR'
structures_fname = 'structures/rattled_structures.extxyz'

# Generate rattled structures
# -----------------------------
atoms_prim = bulk('Si', 'diamond', a=a0)
atoms_ideal = atoms_prim.repeat(dim)


structures = []
for i in range(number_of_structures):
    atoms_tmp = atoms_ideal.copy()
    atoms_tmp.rattle(rattle_amplitude, seed=np.random.randint(1, 1e8))
    atoms_tmp.set_calculator(calc)

    forces = atoms_tmp.get_forces()
    displacements = atoms_tmp.positions - atoms_ideal.get_positions()

    atoms_tmp.new_array('forces', forces)
    atoms_tmp.new_array('displacements', displacements)
    atoms_tmp.calc = None
    atoms_tmp.positions = atoms_ideal.get_positions()
    structures.append(atoms_tmp)


# save structures
if not os.path.isdir(os.path.dirname(structures_fname)):
    os.mkdir(os.path.dirname(structures_fname))
write(primitive_fname, atoms_prim)
write(structures_fname, structures)
