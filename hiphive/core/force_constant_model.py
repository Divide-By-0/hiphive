import numba
import math
import numpy as np
from timeit import default_timer as timer
import hiphive
from hiphive.core.atom_list import AtomList
from hiphive.core.atoms import Atom
from hiphive.core.orbit import Orbit
from hiphive.core.orientation_family import OrientationFamily
from hiphive.core.atoms import (atom_to_spos, spos_to_atom,
                                Atoms, align_super_cell)
from hiphive.core.cluster_list import ClusterList
from hiphive.core.force_constants import ForceConstants
from hiphive.core.utilities import check_HalfL, rotation_to_cart_coord, rotate_tensor
from hiphive.io.logging import hiphive_logger

logger = hiphive_logger.getChild('fcm')


@numba.jit(nopython=True)
def tvl(fc, v, order):
    t = 3**(order-1)
    fc[0:t] *= v[0]
    fc[t:2*t] *= v[1]
    fc[2*t:3*t] *= v[2]
    fc[0:t] = fc[0:t] + fc[t:2*t] + fc[2*t:3*t]


@numba.jit(nopython=True)
def tvr(fc, v, order):
    for i in range(3**(order-1)):
        t = 3*i
        fc[i] = fc[t]*v[0]+fc[t+1]*v[1]+fc[t+2]*v[2]


@numba.jit(nopython=True)
def contraction(fc, d, cluster, pos, order, prefac, f):
    i = 0
    for l in range(pos):
        v = d[cluster[l], :]
        tvl(fc, v, order - i)
        i += 1
    for r in range(order - pos - 1):
        v = d[cluster[order - r - 1], :]
        tvr(fc, v, order - i)
        i += 1
    f[0] = fc[0] * prefac
    f[1] = fc[1] * prefac
    f[2] = fc[2] * prefac


@numba.jit(nopython=True)
def func(positions, prefactors, numbers,
         fc_tmp, fc, order,
         disps,
         cluster, f, F):
    for i in range(numbers):
        pos = positions[i]
        prefac = prefactors[i]
        for j in range(3**order):
            fc_tmp[j] = fc[j]
        contraction(fc_tmp, disps,
                    cluster, pos, order, prefac, f)
        a = cluster[pos]
        F[a, 0] += f[0]
        F[a, 1] += f[1]
        F[a, 2] += f[2]

def func2(positions, prefactors, numbers,
         fc_tmp, fc, order,
         disps,
         cluster, f, F):
    fc = fc.reshape((3,)*order)
    for p, pf in zip(positions, prefactors):
        t = [fc, list(range(order))]
        for i, a in enumerate(cluster):
            if i==p: continue
            t.append(disps[a])
            t.append([i])
        F[cluster[p],:] += pf * np.einsum(*t)


class ForceConstantModel:
    '''This class provides functionality for instantiating force constant
    model (FCM) objects.

    Attributes
    ----------
    atoms : ASE atoms object
        configuration to which the force constant potential is to be applied
    cs : :class:`ForceConstantPotential` object
        a force constant potential
    '''
    def __init__(self, atoms, cs):

        self.atoms = atoms.copy()
        self.orbits = []
        self.cluster_list = ClusterList()
        self.cs = cs
        self._populate_orbits(atoms)

    def _populate_orbits(self, atoms):
        '''Map the orbits from the underlying force constant potential onto the
        supercell structure associated with this force constant model.

        Todo
        ----
        This function *must* be commented.
        '''
        atom_lookup = {}
        cs = self.cs

        aligned_super_cell, scR, _ = align_super_cell(atoms, cs.prim)
        sc = aligned_super_cell.copy()
        sc.pbc = False
        sc.cell = cs.prim.cell
        atom_list = AtomList()
        for spos in sc.basis:
            atom_list.append(spos_to_atom(spos, cs.prim.basis))
        sorted_cluster_list = ClusterList()
        if hasattr(cs, '_rotation_matrices'):
            rotations = []
            for R in cs._rotation_matrices:
                rotations.append(rotation_to_cart_coord(R, cs.prim.cell))

        def get_atom_index(atom):
            tupd_atom = tuple(atom)
            if tupd_atom in atom_lookup:
                return atom_lookup[tupd_atom]
            spos = atom_to_spos(atom, cs.prim.basis)
            pos = np.dot(spos, cs.prim.cell)
            spos = np.dot(pos, np.linalg.inv(aligned_super_cell.cell))
            atom = spos_to_atom(spos, aligned_super_cell.basis)
            atom_lookup[tupd_atom] = atom.site
            return atom.site

        def get_mapped_cluster(cluster, offset):
            new_cluster = []
            for atom_index in cluster:
                atom = cs.atom_list[atom_index]
                translated_atom = Atom(atom.site, np.add(atom.offset, offset))
                index = get_atom_index(translated_atom)
                new_cluster.append(index)
            return new_cluster
        for orbit_index, orbit in enumerate(cs.orbits):

            new_orbit = Orbit()
            new_orbit.order = orbit.order

            if len(orbit.eigentensors) > 0:
                ets = []
                for et in orbit.eigentensors:
                    ets.append(rotate_tensor(et, scR))
                new_orbit.eigentensors = ets
                new_orbit.force_constant = np.zeros(ets[0].shape)
            else:
                new_orbit.force_constant = rotate_tensor(orbit.force_constant, scR)
            cluster = cs.cluster_list[orbit.prototype_index]
            _, pos, counts = np.unique(np.array(cluster),
                                       return_index=True, return_counts=True)
            new_orbit.positions = pos
            prefactor = -1 / np.prod(list(map(math.factorial, counts)))
            new_orbit.prefactors = np.array([prefactor * c for c in counts])

            for of in orbit.orientation_families:

                new_of = OrientationFamily()
                if len(orbit.eigentensors) > 0:
                    ets = []
                    R_inv = rotations[of.symmetry_index].T
                    for et in orbit.eigentensors:
                        et_of = rotate_tensor(et, R_inv)
                        ets.append(rotate_tensor(et_of, scR))
                    new_of.eigentensors = ets
                    new_of.force_constant = np.zeros(ets[0].shape)
                else:
                    new_of.force_constant = rotate_tensor(of.force_constant, scR)

                cluster = cs.cluster_list[of.cluster_indices[0]]
                if isinstance(cs, hiphive.ClusterSpace):
                    perm = cs.permutations[of.permutation_indices[0]]
                    cluster = [cluster[i] for i in np.argsort(perm)]
                for atom in atom_list:
                    if not atom.site == cs.atom_list[cluster[0]].site:
                        continue
                    offset = atom.offset
                    new_cluster = get_mapped_cluster(cluster, offset)
                    sorted_new_cluster = sorted(new_cluster)
                    if sorted_new_cluster in sorted_cluster_list:
                        raise Exception('Found cluster twice! Check cutoff!')
                    sorted_cluster_list.append(sorted_new_cluster)
                    self.cluster_list.append(new_cluster)
                    new_cluster_index = len(self.cluster_list) - 1
                    new_of.cluster_indices.append(new_cluster_index)
                new_orbit.orientation_families.append(new_of)
            self.orbits.append(new_orbit)
        if isinstance(cs, hiphive.ClusterSpace):
            self.parameters = np.zeros(self.cs.num_degrees_of_freedom)

    def get_force_constants(self):
        '''Obtain the force constants in the form of a dictionary, which can be
        used to set up for example a :class:`calculator` object.

        Returns
        -------
        dict
            the complete set of force constants; the key is a tuple of the atom
            indices comprising a cluster
        '''

        fcs = {}
        for orbit in self.orbits:
            for of in orbit.orientation_families:
                fc = of.force_constant
                for cluster_index in of.cluster_indices:
                    cluster = self.cluster_list[cluster_index]
                    argsort = np.argsort(cluster)
                    cluster = sorted(cluster)
                    fcs[tuple(cluster)] = fc.transpose(argsort)
        return ForceConstants(fcs)

    def set_parameters(self, parameters):
        self.parameters = parameters
        mapped_parameters = self.cs._map_parameters(parameters)
        p = 0
        for orb in self.orbits:
            orb.force_constant *= 0
            for et, a in zip(orb.eigentensors, mapped_parameters[p:]):
                orb.force_constant += et * a
            for of in orb.orientation_families:
                of.force_constant *= 0
                for et, a in zip(of.eigentensors, mapped_parameters[p:]):
                    of.force_constant += et * a
            p += len(orb.eigentensors)

    def get_parameters(self):
        return self.parameters

    def get_forces(self, displacements):
        F = np.zeros(displacements.shape)
        f = np.zeros(3)
        for orbit in self.orbits:
            if np.allclose(orbit.force_constant, 0):
                continue
            order = orbit.order
            positions = orbit.positions
            prefactors = orbit.prefactors
            for of in orbit.orientation_families:
                fc = of.force_constant.flatten()
                fc_tmp = fc.copy()
                for cluster_index in of.cluster_indices:
                    cluster = self.cluster_list[cluster_index]
#                    argsort = np.argsort(cluster)
#                    cluster = sorted(cluster)
#                    _, positions, counts = np.unique(cluster, return_counts=True, return_index=True)
#                    prefac = -1 / np.prod(list(map(math.factorial, counts)))
#                    prefactors = [prefac * c for c in counts]
#                    fc = of.force_constant.transpose(argsort)
#                    F_tmp = F.copy()
#                    for p, pf in zip(positions, prefactors):
#                        t = [fc.reshape([3]*order), list(range(order))]
#                        for i in range(order):
#                            if i==p: continue
#                            t.append(displacements[cluster[i]])
#                            t.append([i])
#                        F[cluster[p],:] += pf * np.einsum(*t)
#                    fc = fc.flatten()
#                    fc_tmp = fc.copy()
                    F_numba = F.copy()
                    F_einsum = F.copy()
                    func(positions, prefactors, len(prefactors),
                         fc_tmp, fc, order,
                         displacements,
                         cluster, f, F_numba)
                    func2(positions, prefactors, len(prefactors),
                         fc_tmp, fc, order,
                         displacements,
                         cluster, f, F_einsum)
                    assert np.allclose(F_numba, F_einsum), np.max(F_numba-F_einsum)
                    F = F_numba
        #assert np.allclose(ase_forces, F), np.max(F - ase_forces)
        return F

    def get_fit_matrix(self, displacements):

        M = np.zeros((displacements.shape[0] * 3,
                      len(self.parameters)))
        for i in range(len(self.parameters)):
            parameters = np.zeros(len(self.parameters))
            parameters[i] = 1.0
            self.set_parameters(parameters)
            M[:, i] = self.get_forces(displacements).flatten()
        return M
