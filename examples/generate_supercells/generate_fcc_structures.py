'''
Generate rattle structures using two methods normal-rattle and
monte-carlo-rattle.

This parameters in this example is setup in such a way as to generate similar
magnitude of the displacements using both methods.

This may take a few minutes to runs
'''

from ase.build import bulk
from ase.io import write
from hiphive.structure_generation import (generate_rattled_structures,
                                          generate_mc_rattled_structures)


# parameters
size = 6
n_configs = 50
rattle_std = 0.3
min_distance = 2.4

# atoms objects
prim = bulk('Al', 'fcc', a=4.05)
supercell = prim.repeat(size)
reference_positions = supercell.get_positions()

# rattle
structures_rattle = generate_rattled_structures(
    supercell, n_configs, rattle_std)
structures_mc_rattle = generate_mc_rattled_structures(
    supercell, n_configs, rattle_std/4, min_distance, N_iter=30)

# write structures
write('reference_structure.xyz', supercell)
write('structures_rattle.extxyz', structures_rattle)
write('structures_mc_rattle.extxyz', structures_mc_rattle)
