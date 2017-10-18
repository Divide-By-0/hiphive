import subprocess
import glob
import os

import numpy as np
from ase.io import write, read
from ase.build import bulk

from phono3py_helpers import write_vaspruns
from lammps_tools.ase_calculators import get_single_calculator


# Parameters
# ----------------------

a0 = 5.4323356555
dim = 2
rattle_amplitude = 0.03
number_of_structures = 5
potential_file = '/home/erikfr/projects/lammps_potentials/Si.tersoff'
calc = get_single_calculator(potential_file, 'Si', 'tersoff',
                             pair_coeff_tag='Si(B)')


# Phono3py calculation
# ------------------------
work_dir = 'phono3py_calculation/'
if not os.path.exists(work_dir):
    os.makedirs(work_dir)
os.chdir(work_dir)

# Setup POSCAR
atoms_prim = bulk('Si', 'diamond', a=a0, cubic=True)
write('POSCAR', atoms_prim, format='vasp')

# Generate displaced supercells
subprocess.call('phono3py -d --dim=\"%d %d %d\"' % (dim, dim, dim), shell=True)
if not os.path.exists('poscars'):
    os.makedirs('poscars')
else:
    subprocess.call('rm poscars/*', shell=True)
subprocess.call('mv POSCAR-* poscars', shell=True)

# Compute forces and write vasprun-xxx.xml
poscars = glob.glob('poscars/POSCAR-*')
if not os.path.exists('vaspruns'):
    os.makedirs('vaspruns')
else:
    subprocess.call('rm vaspruns/*', shell=True)

write_vaspruns('vaspruns/', poscars, calc, translate=True)
subprocess.call('phono3py --cf3 vaspruns/vasprun.xml*', shell=True)

# Write fc2 and fc3
subprocess.call('phono3py --dim=\"%d %d %d\" --sym_fc3r --sym_fc2 --tsym'
                % (dim, dim, dim), shell=True)
os.chdir('..')

# Generate rattled structures
# -----------------------------
atoms_ideal = read(os.path.join(work_dir, 'SPOSCAR'))
np.random.seed(42)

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

write('rattled-configurations.xyz', structures)
