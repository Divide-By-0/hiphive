import numpy as np
from hiphive import ClusterSpace, ForceConstantPotential
from hiphive.core.structure_container import StructureContainer
from ase.io import write, read
from ase.build import bulk
from ase.calculators.emt import EMT

# setup
cutoffs = [6.0]
atoms_ideal = bulk('Al', 'fcc', a=4.05, cubic=True).repeat(4)
ideal_positions = atoms_ideal.get_positions()
calc = EMT()

supercells = []
for i in range(3):
    atoms = atoms_ideal.copy()
    atoms.rattle(0.01, seed=500*i+123)
    atoms.set_calculator(calc)
    atoms.new_array('forces', atoms.get_forces())
    atoms.new_array('displacements', atoms.positions - ideal_positions)
    atoms.positions = ideal_positions
    atoms.calc = None
    supercells.append(atoms)

write('supercells.extxyz', supercells, format='extxyz')
supercells = read('supercells.extxyz@:')
supercells[-1].set_calculator(calc)

# test
cs = ClusterSpace(bulk('Al', 'fcc', a=4.05), cutoffs, sum_rules=False)
sc = StructureContainer(cs, supercells)
sc.add_structure(supercells[-1], user_tag='ABC')
sc.print_structures()

M, f = sc.get_fit_data()
a = np.linalg.lstsq(M, f)[0]

fcp = ForceConstantPotential(cs, a)
fcs = fcp.get_force_constants(atoms_ideal)

import matplotlib.pyplot as plt
plt.plot(np.dot(M, a), f, '.')
plt.show()
