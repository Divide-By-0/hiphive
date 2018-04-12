from ase.io import read
from hiphive import ClusterSpace, StructureContainer


structures = read('structures/rattled_structures.extxyz@:')
cutoffs = [12]

cs = ClusterSpace(structures[0], cutoffs)
sc = StructureContainer(cs)
for structure in structures:
    sc.add_structure(structure)

sc.save_to_file('structure_container')
