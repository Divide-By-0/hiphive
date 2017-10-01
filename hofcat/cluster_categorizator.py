from hofcat.atom_list import AtomList
from hofcat.atoms import Atom, atom_to_spos, spos_to_atom
from hofcat.orbit import Orbit
from hofcat.orientation_family import OrientationFamily
import numpy as np


def categorize_clusters(cluster_list, atom_list, rotation_matrices,
                        translation_vectors, permutations, prim):
    orbits = []
    ghosts = AtomList()

    print('Creating permutation map...', flush=True)
    permutation_map = np.zeros((len(atom_list), len(rotation_matrices)),
                               dtype=int)
    spos_list = [atom_to_spos(atom, prim.basis) for atom in atom_list]
    for sym_index, (R, T) in enumerate(zip(rotation_matrices,
                                           translation_vectors)):
        for atom_index, spos in enumerate(spos_list):
            new_spos = np.dot(R, spos) + T
            new_atom = spos_to_atom(new_spos, prim.basis)
            if new_atom in atom_list:
                permutation_map[atom_index, sym_index] = \
                    atom_list.index(new_atom)
            else:
                if new_atom not in ghosts:
                    ghosts.append(new_atom)
                permutation_map[atom_index, sym_index] = \
                    len(atom_list) + ghosts.index(new_atom)

    print('Categorizing clusters...', flush=True)
    cluster_is_found = [False] * len(cluster_list)
    for cluster_index, cluster in enumerate(cluster_list):
        if cluster_is_found[cluster_index]:
            continue
        new_orbit = Orbit()

        cluster_atoms = [atom_list[i] for i in cluster]
        size = 0
        for i in range(len(cluster_atoms)):
            for j in range(i + 1, len(cluster_atoms)):
                pi = np.dot(atom_to_spos(cluster_atoms[i], prim.basis),
                            prim.cell)
                pj = np.dot(atom_to_spos(cluster_atoms[j], prim.basis),
                            prim.cell)
                size = max(np.linalg.norm(pi-pj), size)
        new_orbit.size = size
        new_orbit.order = len(cluster)

        for sym_index in range(len(rotation_matrices)):
            new_orientation_family = OrientationFamily(sym_index)
            transformed_cluster = permutation_map[cluster, sym_index]
            transformed_cluster_atoms = []
            for atom_index in transformed_cluster:
                if atom_index < len(atom_list):
                    transformed_cluster_atoms.append(atom_list[atom_index])
                else:
                    transformed_cluster_atoms.append(ghosts[atom_index
                                                            - len(atom_list)])
            for atom in transformed_cluster_atoms:
                offset = atom.offset
                translated_cluster = []
                for atom in transformed_cluster_atoms:
                    new_atom = Atom(atom.site,
                                    np.subtract(atom.offset, offset))
                    translated_cluster.append(atom_list.index(new_atom))
                argsort = np.argsort(translated_cluster).tolist()
                perm_index = permutations.index(argsort)
                translated_cluster.sort()
                translated_cluster_index = \
                    cluster_list.index(translated_cluster)
                if cluster_index == translated_cluster_index:
                    if (sym_index, perm_index) not in \
                            new_orbit.eigensymmetries:
                        new_orbit.eigensymmetries.append((sym_index,
                                                          perm_index))
                if not cluster_is_found[translated_cluster_index]:
                    cluster_is_found[translated_cluster_index] = True
                    new_orientation_family.cluster_indices.\
                        append(translated_cluster_index)
                    new_orientation_family.permutation_indices.\
                        append(perm_index)
            if len(new_orientation_family.cluster_indices) > 0:
                new_orbit.orientation_families.append(new_orientation_family)
            print(sum(cluster_is_found), '/', len(cluster_is_found), end='\r',
                  flush=True)
        orbits.append(new_orbit)
    return orbits
