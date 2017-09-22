"""
Force constant model
"""
import numpy as np

from .atom_list import AtomList
from .atom import Atom
from .orbit import Orbit
from .orientation_family import OrientationFamily
from .utility import atom_to_spos, spos_to_atom, Atoms, align_super_cell
from .cluster_list import ClusterList


class ForceConstantModel:
    """ForceConstantModel class """
    def __init__(self, atoms, fcp):
        print('Creting fcm...', flush=True)
        self.fcp = fcp
        self.cutoffs = fcp.cutoffs
        self.rotation_matrices = fcp.rotation_matrices
        self.translation_vectors = fcp.translation_vectors
        self.permutations = fcp.permutations
        self.super_cell = Atoms(atoms.copy())
        self.aligned_super_cell = None
        self.alignment_rotation = None
        self.alignment_translation = None
        self.orbits = []
        self.atom_list = AtomList()
        self.cluster_list = ClusterList()
        sc, R, T = align_super_cell(self.super_cell, fcp.prim)
        self.aligned_super_cell = sc.copy()
        self.alignment_rotation = R
        self.alignment_translation = T
        sc.pbc = False
        sc.cell = self.fcp.prim.cell
        for spos in sc.basis:
            self.atom_list.append(spos_to_atom(spos, self.fcp.prim.basis))
        self._brush()
        self._precompute_eigentensors()

    @property
    def parameters(self):
        parameters = []
        for orbit in self.orbits:
            parameters.extend(orbit.parameters)
        return parameters

    @parameters.setter
    def parameters(self, parameters):
        i = 0
        for orbit in self.orbits:
            for j in range(len(orbit.parameters)):
                orbit.parameters[j] = parameters[i]
                i += 1

    def _brush(self):
        atom_lookup = {}

        def get_atom_index(atom):
            tupd_atom = tuple(atom)
            if tupd_atom in atom_lookup:
                return atom_lookup[tupd_atom]
            spos = atom_to_spos(atom, self.fcp.prim.basis)
            pos = np.dot(spos, self.fcp.prim.cell)
            spos = np.dot(pos, np.linalg.inv(self.aligned_super_cell.cell))
            atom = spos_to_atom(spos, self.aligned_super_cell.basis)
            atom_lookup[tupd_atom] = atom.site
            return atom.site

        def get_mapped_cluster(cluster, offset):
            new_cluster = []
            for atom_index in cluster:
                atom = self.fcp.atom_list[atom_index]
                translated_atom = Atom(atom.site, np.add(atom.offset, offset))
                index = get_atom_index(translated_atom)
                new_cluster.append(index)
            return new_cluster

        for orbit in self.fcp.orbits:
            new_orbit = Orbit()
            new_orbit.eigentensors = orbit.eigentensors
            new_orbit.parameters = orbit.parameters
            new_orbit.order = orbit.order
            new_orbit.size = orbit.size
            for of in orbit.orientation_families:
                new_orientation_family = OrientationFamily(
                        symmetry_index=of.symmetry_index)
                prototype_cluster = \
                    self.fcp.cluster_list[of.cluster_indices[0]]
                perm = self.permutations[of.permutation_indices[0]]
                prototype_cluster = [prototype_cluster[i] for i in
                                     np.argsort(perm)]
                for atom in self.atom_list:
                    if not atom.site == self.fcp.\
                            atom_list[prototype_cluster[0]].site:
                        continue
                    offset = atom.offset
                    new_cluster = get_mapped_cluster(prototype_cluster, offset)
                    argsort = np.argsort(new_cluster).tolist()
                    new_cluster.sort()
                    self.cluster_list.append(new_cluster)
                    new_cluster_index = len(self.cluster_list)-1
                    new_perm_index = self.permutations.index(argsort)
                    new_orientation_family.cluster_indices.\
                        append(new_cluster_index)
                    new_orientation_family.permutation_indices.\
                        append(new_perm_index)
                new_orbit.orientation_families.append(new_orientation_family)
            self.orbits.append(new_orbit)

    def _precompute_eigentensors(self):
        for orbit in self.orbits:
            order = orbit.order
            for of in orbit.orientation_families:
                R = self.rotation_matrices[of.symmetry_index]
                R = np.linalg.inv(np.dot(np.dot(self.fcp.prim.cell.T, R),
                                  np.linalg.inv(self.fcp.prim.cell.T)))
                ets = []
                for et in orbit.eigentensors:
                    tensors = [et, list(range(order))]
                    for i in range(order):
                        tensors.append(R)
                        tensors.append([i, i + order])
                    fc = np.einsum(*tensors)
                    ets.append(fc)
                of.eigentensors = ets

    def get_eigentensor(self, cluster):
        inv_perm = np.argsort(np.argsort(cluster)).tolist()
        sorted_cluster = sorted(cluster)
        if sorted_cluster in self.cluster_list:
            sorted_cluster_index = self.cluster_list.index(sorted_cluster)
        else:
            return np.zeros((3,) * len(cluster))
        for orbit in self.orbits:
            for of in orbit.orientation_families:
                if sorted_cluster_index in of.cluster_indices:
                    ind = of.cluster_indices.index(sorted_cluster_index)
                    perm_ind = of.permutation_indices[ind]
                    perm = self.permutations[perm_ind]
                    fc_proto = np.zeros((3,) * len(cluster))
                    for et, a in zip(orbit.eigentensors, orbit.parameters):
                        fc_proto += et * a
                    R = self.rotation_matrices[of.symmetry_index]
                    R = np.linalg.inv(
                            np.dot(np.dot(self.fcp.prim.cell.T, R),
                                   np.linalg.inv(self.fcp.prim.cell.T)))
                    tensors = [fc_proto, list(range(len(cluster)))]
                    for i in range(len(cluster)):
                        tensors.append(R)
                        tensors.append([i, i + len(cluster)])
                    fc = np.einsum(*tensors)
                    fc = fc.transpose(perm)
                    fc = fc.transpose(inv_perm)
                    tensors = [fc, list(range(len(cluster)))]
                    for i in range(len(cluster)):
                        tensors.append(self.alignment_rotation)
                        tensors.append([i, i+len(cluster)])
                    fc = np.einsum(*tensors)
                    return fc
