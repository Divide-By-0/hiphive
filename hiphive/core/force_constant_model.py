import numpy as np
from hiphive.core.atom_list import AtomList
from hiphive.core.atoms import Atom
from hiphive.core.orbit import Orbit
from hiphive.core.orientation_family import OrientationFamily
from hiphive.core.atoms import (atom_to_spos, spos_to_atom,
                                Atoms, align_super_cell)
from hiphive.core.cluster_list import ClusterList
from hiphive.core.force_constants import ForceConstants
from hiphive.io.logging import hiphive_logger
from timeit import default_timer as timer
logger = hiphive_logger.getChild('fcm')
from hiphive.core.utilities import check_HalfL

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
        logger.info('Creating force constant model...')
        self.fcp = fcp
        self.cutoffs = fcp.cutoffs
        if not check_HalfL(atoms.cell, max(self.cutoffs.values())):
            raise Exception('Cutoff not compatible with supercell!')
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
        logger.info('Aligning supercell...')
        sc, R, T = align_super_cell(self.super_cell, fcp.prim)
        self.aligned_super_cell = sc.copy()
        self.alignment_rotation = R
        self.alignment_translation = T
        sc.pbc = False
        sc.cell = self.fcp.prim.cell
        for spos in sc.basis:
            self.atom_list.append(spos_to_atom(spos, self.fcp.prim.basis))
        logger.info('Populating orbits...')
        start = timer()
        self._populate_orbits()
        logger.info('TIME: {:.3f}'.format(timer() - start))
        logger.info('Precomputing eigentensors...')
        start = timer()
        self._precompute_eigentensors()
        logger.info('TIME: {:.3f}'.format(timer() - start))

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
        '''Map the orbits from the underlying force constant potential onto the
        supercell structure associated with this force constant model.

        Todo
        ----
        This function *must* be commented.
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

        for orbit_index, orbit in enumerate(self.fcp.orbits):
            print(orbit_index, '/', len(self.fcp.orbits), end='\r', flush=True)
            new_orbit = Orbit()
            new_orbit.eigentensors = orbit.eigentensors
            new_orbit.parameters = orbit.parameters.copy()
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
                    if new_cluster in self.cluster_list:
                        raise Exception('Found cluster twice! Check cutoff!')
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
        need not have a docstring but it *must* be documented.
        '''

        for orbit_index, orbit in enumerate(self.orbits):
            print(orbit_index, '/', len(self.orbits), end='\r', flush=True)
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
        '''
        logger.info('Obtaining force constants...')
        R_cart = []
        for R in self.rotation_matrices:
            R_cart.append(np.linalg.inv(
                          np.dot(np.dot(self.fcp.prim.cell.T, R),
                                 np.linalg.inv(self.fcp.prim.cell.T))))
        fcs = {}
        for orbit_index, orbit in enumerate(self.orbits):
            print(orbit_index, '/', len(self.orbits), end='\r', flush=True)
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
        return ForceConstants(fcs)
