from ase.build import bulk
import hiphive.core.local_symmetry as ls
from ase.cluster import Icosahedron
import numpy as np
import spglib
from hiphive.core.get_clusters import get_clusters
import ase
from local_symmetry import prepare_structure, get_rot, check_with_spglib

atoms = bulk('Al', crystalstructure='sc', a=1).repeat(4)
atoms.pbc = False
cutoff = 1.1

atoms = Icosahedron(latticeconstant=1, symbol='Au', noshells=7)

atoms_spg = atoms.copy()
atoms_spg.cell += np.eye(3)*2*cutoff
atoms_spg.positions += cutoff
atoms_spg.pbc = True

print('spg sites:',
      len(set(spglib.get_symmetry_dataset(atoms_spg)['equivalent_atoms'])))

nl = ls.get_neighbor_list(atoms, cutoff)

sites = ls.categorize_atoms(atoms, nl)

print('sites:', len(set(sites)))

clusters = ls.generate_clusters(atoms, nl, 2)

orbits = ls.categorize_clusters(atoms, clusters, nl)
print('orbits:', len(orbits))

print('Categorize atoms in a simple cubic cluster')
atoms = bulk('Al', crystalstructure='sc', a=1).repeat(4)
atoms.pbc = False
cutoff = 1.1
# protos contains 2-tuples with positions and numbers describing the site
# orbits contains the sites for the atoms. I.e. atom i in atoms sits on a site
# of type site_type=orbits[i] which is described by protos[site_type]
nl = ls.get_neighbor_list(atoms, cutoff)
protos, orbits = ls.categorize_atoms(atoms, nl)
print('Found {} different sites'.format(len(protos)))
print('Categorize atoms in a simple cubic cluster')
cutoffs = {2: 1.1}
order = 2
clusters = get_clusters(atoms, {order: cutoffs[order]}, len(atoms),
                        multiplicity=False)
clusters = [list(cluster) for cluster in clusters]
distance_matrix = ls.get_distance_matrix(atoms)
nl = ls.get_neighbor_list(atoms, cutoffs[2])
_, sites = ls.categorize_atoms(atoms, nl)
environs, protos, orbits, rotations = ls.categorize_clusters(atoms, clusters,
                                                             sites, nl,
                                                             distance_matrix)
print('Found {} orbits'.format(len(protos)))

print('Analyzing clathrate')
atoms = ase.io.read('BaGaGe_prim_T300', format='vasp')
cutoff = 5
clusters = get_clusters(atoms, {2: cutoff}, len(atoms), multiplicity=False)
clusters = [list(cluster) for cluster in clusters]
distance_matrix = ls.get_distance_matrix(atoms)
nl = ls.get_neighbor_list(atoms, cutoff)
_, sites = ls.categorize_atoms(atoms, nl)
environs, protos, orbits, rotations = ls.categorize_clusters(atoms, clusters,
                                                             sites, nl,
                                                             distance_matrix)
print('Found {} orbits'.format(len(protos)))

print('Analyzing bulk Al')
atoms = bulk('Al')
cutoff = 5
pos, num = prepare_structure(atoms, 0, cutoff)
R_list = get_rot(pos, num, pos, num)
check_with_spglib(R_list, atoms)
print('Found {} rotations'.format(len(R_list)))

print('Analyzing bulk Si')
atoms = bulk('Si')
cutoff = 5
pos1, num1 = prepare_structure(atoms, 0, cutoff)
R_list1 = get_rot(pos1, num1, pos1, num1)
pos2, num2 = prepare_structure(atoms, 1, cutoff)
R_list2 = get_rot(pos1, num1, pos2, num2)
R_list = R_list1 + R_list2
check_with_spglib(R_list, atoms)
print('Found {} rotations'.format(len(R_list)))
