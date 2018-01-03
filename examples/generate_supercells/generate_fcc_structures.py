'''
Generate rattle structures using two methods normal-rattle and
monte-carlo-rattle.
'''

from ase.build import bulk
from ase.io import write
from hiphive.structure_generation import (get_rattled_structures,
                                          get_mc_rattled_structures)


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
structures_rattle = get_rattled_structures(supercell, n_configs, rattle_std)
structures_mc_rattle = get_mc_rattled_structures(
    supercell, n_configs, rattle_std/4, min_distance, N_iter=30)

# write structures
write('reference_structure.xyz', supercell)
write('structures_rattle.extxyz', structures_rattle)
write('structures_mc_rattle.extxyz', structures_mc_rattle)
