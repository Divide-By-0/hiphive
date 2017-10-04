import numpy as np
from hiphive.core.atom_list import AtomList
from hiphive.core.atoms import Atom
from hiphive.core.orbit import Orbit
from hiphive.core.orientation_family import OrientationFamily
from hiphive.core.atoms import (atom_to_spos, spos_to_atom,
                                Atoms, align_super_cell)
from hiphive.core.cluster_list import ClusterList


class ForceConstantModel:
    '''This class provides functionality for instantiating force constant
    model (FCM) objects.

    Attributes
    ----------
    atoms : ASE atoms object
        configuration to which the force constant potential is to be applied
    fcp : :class:`ForceConstantPotential` object
        a force constant potential
    '''
    def __init__(self, atoms, fcp):
        print('Creating force constant model...', flush=True)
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
        self._populate_orbits()
        self._precompute_eigentensors()

    def get_data(self):
        '''Retrieve detailed information about the force constant model.

        Returns
        -------
        list
            a list of dictionaries, each of which represents one orbit and
            contains information concerning e.g.,

            * the index of the orbit (`index`)
            * the number of :term:`orientation families <orientation family>`
              (`number of ofs`)
            * the prototypical cluster (`prototype index`, `prototype`)
            * the parameters (`parameters`)
            * the order of the force constant (`order`)
            * the geometric size of the cluster (`size`)
        '''
        R_cart = []
        for R in self.rotation_matrices:
            R_cart.append(np.linalg.inv(
                          np.dot(np.dot(self.fcp.prim.cell.T, R),
                                 np.linalg.inv(self.fcp.prim.cell.T))))
        data = []
        p = 0
        for orbit_index, orbit in enumerate(self.orbits):
            order = orbit.order
            d = {}
            d['index'] = orbit_index
            d['number of ofs'] = len(orbit.orientation_families)
            d['prototype index'] = orbit.prototype_index
            d['prototype'] = self.cluster_list[orbit.prototype_index]
            d['parameter indices'] = np.arange(p, p + len(orbit.parameters))\
                                       .tolist()
            p += len(orbit.parameters)
            d['parameters'] = orbit.parameters
            d['order'] = order
            d['size'] = orbit.size
            d['geometrical order'] = len(set(d['prototype']))
            n = 0
            for of in orbit.orientation_families:
                n += len(of.cluster_indices)
            d['number of clusters'] = n
            d['eigentensors'] = []
            fc = np.zeros((3,) * order)
            for et, a in zip(orbit.eigentensors, orbit.parameters):
                tensors = [et, list(range(order))]
                for i in range(order):
                    tensors.append(self.alignment_rotation)
                    tensors.append([i, i + order])
                et_tmp = np.einsum(*tensors)
                perm = self.permutations[orbit.orientation_families[0].
                                         permutation_indices[0]]
                et_tmp = et_tmp.transpose(perm)
                d['eigentensors'].append(et_tmp)
                fc += et_tmp * a
            d['fc'] = fc
            data.append(d)
        return data

    @property
    def parameters(self):
        '''list : parameters of force constant model'''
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

    def _populate_orbits(self):
        '''
        Todo
        ----
        As discussed, the term "brush" is at least questionable for the task
        that is being carried out here. It could be renamed to e.g.,
        `_populate` or `_fill` or `_expand` or `_expand_fcp_to_structure` or
        similar. Also the method *must be documented/commented*.
        '''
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
        '''
        Todo
        ----
        Describe purpose and comment code. Since this is an internal method it
        need not have a docstring.
        '''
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

    def get_forceconstants(self):
        '''Obtain the force constants in the form of a dictionary, which can be
        used to set up for example a :class:`calculator` object.

        Returns
        -------
        dict
            the complete set of force constants; the key is a tuple of the atom
            indices comprising a cluster

        Todo
        ----
        Rename the method to `get_forceconstants`.
        '''

        R_cart = []
        for R in self.rotation_matrices:
            R_cart.append(np.linalg.inv(
                          np.dot(np.dot(self.fcp.prim.cell.T, R),
                                 np.linalg.inv(self.fcp.prim.cell.T))))
        fcs = {}
        for orbit in self.orbits:
            order = orbit.order
            fc_proto = np.zeros((3,) * order)
            for et, a in zip(orbit.eigentensors, orbit.parameters):
                fc_proto += et * a
            for of in orbit.orientation_families:
                R = R_cart[of.symmetry_index]
                tensors = [fc_proto, list(range(order))]
                for i in range(order):
                    tensors.append(R)
                    tensors.append([i, i + order])
                fc = np.einsum(*tensors)
                for cluster_index, perm_index in zip(of.cluster_indices,
                                                     of.permutation_indices):
                    fc_tmp = fc.transpose(self.permutations[perm_index])
                    tensors = [fc_tmp, list(range(order))]
                    for i in range(order):
                        tensors.append(self.alignment_rotation)
                        tensors.append([i, i + order])
                    fc_tmp = np.einsum(*tensors)
                    fcs[tuple(self.cluster_list[cluster_index])] = fc_tmp
        return fcs
