from hofcat.cluster_list import ClusterList
from hofcat.atoms import atom_to_spos, Atoms
import numpy as np
from ase.neighborlist import NeighborList
import itertools


def generate_clusters(prim, atom_list, cutoffs, multiplicity=True):

    print('Creating neighbor matrices...', flush=True)
    spos = [atom_to_spos(atom, prim.basis) for atom in atom_list]
    atoms = Atoms(cell=prim.cell, scaled_positions=spos, pbc=False)
    nAtoms = len(atom_list)
    neighbor_matrices = {}
    neighbor_matrices[1] = np.eye(nAtoms, dtype=bool)
    for order, cutoff in cutoffs.items():
        nl = NeighborList([cutoff / 2] * nAtoms, skin=0, bothways=True)
        nl.build(atoms)
        neighbor_matrix = np.zeros((nAtoms, nAtoms), dtype=bool)
        for i in range(nAtoms):
            indices, _ = nl.get_neighbors(i)
            neighbor_matrix[i, indices] = True
        neighbor_matrices[order] = neighbor_matrix

    print('Generating clusters...', flush=True)
    cluster_list = ClusterList()
    nPrim = len(prim)
    for order in cutoffs.keys():
        if multiplicity:
            iterator = itertools.combinations_with_replacement(range(nAtoms),
                                                               order)
        else:
            iterator = itertools.combinations(range(nAtoms), order)
        for tup in iterator:
            if tup[0] >= nPrim:
                break
            cutoff_order = len(set(tup))
            if np.all(neighbor_matrices[cutoff_order][tup, :][:, tup]):
                cluster_list.append(list(tup))
    return cluster_list
