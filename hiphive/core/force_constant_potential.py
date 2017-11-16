import numpy as np
import itertools as it
import spglib as spg
import itertools
from collections import Counter, defaultdict
from scipy.linalg import lu
from ase.neighborlist import NeighborList
from hiphive.core.atoms import Atom, Atoms, atom_to_spos
from hiphive.core.atom_list import AtomList
from hiphive.core.get_clusters import get_clusters
from hiphive.core.get_orbits import get_orbits
from hiphive.core.eigentensor_symmetrizer import symmetrize_tensor
from hiphive.io.logging import hiphive_logger
from timeit import default_timer as timer
from hiphive.core.utilities import rotation_to_cart_coord, rotate_tensor
from hiphive.core.orbit import Orbit
from hiphive.core.orientation_family import OrientationFamily
from hiphive.core.force_constant_model import ForceConstantModel




class ForceConstantPotential:

    def __init__(self, cs, parameters):

        self.prim = cs.prim.copy()
        self.cluster_list = cs.cluster_list.copy()
        self.atom_list = cs.atom_list.copy()
        self.orbits = []
        self.spacegroup = cs.spacegroup

        parameters = cs._map_parameters(parameters)
        p = 0
        for orb in cs.orbits:
            new_orbit = Orbit()
            fc = np.zeros(orb.eigentensors[0].shape)
            for et, a in zip(orb.eigentensors, parameters[p:]):
                fc += et * a
            new_orbit.force_constant = fc
            new_orbit.order = orb.order
            new_orbit.radius = orb.radius
            new_orbit.maximum_distance = orb.maximum_distance
            for of in orb.orientation_families:
                new_of = OrientationFamily()
                new_of.cluster_indices = of.cluster_indices.copy()
                sym_ind = of.symmetry_index
                R = rotation_to_cart_coord(cs._rotation_matrices[sym_ind],
                                           cs.prim.cell)
                fc = rotate_tensor(new_orbit.force_constant, R.T)
                perm_ind = of.permutation_indices[0]
                perm = cs._permutations[of.permutation_indices[0]]
                new_of.force_constant = fc.transpose(perm)
                new_orbit.orientation_families.append(new_of)
            self.orbits.append(new_orbit)
            p += len(orb.eigentensors)
        
    def get_orbit_data(self):
        '''Retrieve detailed information about the force constant potential.

        Returns
        -------
        list
            a list of dictionaries, each of which represents one orbit and
            contains information concerning e.g.,

            * the index of the orbit (`index`)
            * the number of :term:`orientation families <orientation family>`
              (`orientation families`)
            * the prototypical cluster (`prototype index`, `prototype`)
            * the order of the force constant (`order`)
            * the geometric radius of the cluster (`radius`)
        '''
        data = []
        p = 0
        for orbit_index, orbit in enumerate(self.orbits):
            d = {}
            d['index'] = orbit_index
            d['order'] = orbit.order
            d['orientation families'] = len(orbit.orientation_families)
            d['prototype cluster index'] = orbit.prototype_index
            d['prototype cluster atom indices'] = \
                    self.cluster_list[orbit.prototype_index]
            types = []
            for a in self.cluster_list[orbit.prototype_index]:
                types.append(self.prim.numbers[self.atom_list[a][0]])
            d['prototype cluster atom types'] = types
            p += len(orbit.eigentensors)
            d['radius'] = orbit.radius
            d['maximum distance'] = orbit.maximum_distance
            d['geometrical order'] = \
                    len(set(d['prototype cluster atom indices']))
            d['force constant'] = orbit.force_constant
            data.append(d)
        return data
    
    def print_summary(self):
        orbits = self.get_orbit_data()
        orbit_counts = Counter([orbit['order'] for orbit in orbits])
        cluster_counts = defaultdict(lambda: 0)
        for orbit in orbits:
            cluster_counts[orbit['order']] += orbit['orientation families']
        print('Spacegroup {}'.format(self.spacegroup))
        for order in sorted(orbit_counts.keys()):
            print('Order {}, #orbits {}, #cluster {}'.format(
                  order, orbit_counts[order], cluster_counts[order]))
        print('Cell:\n{}'.format(self.prim.cell))
        print('Basis: {}'.format(self.prim.basis))
        print('Numbers: {}'.format(self.prim.numbers))
        s = 'Total number of orbits {}, '.format(len(orbits))
        s += 'total number of clusters {} '.format(sum(cluster_counts.values()))
        print(s)

    def get_force_constants(self, atoms):
        return ForceConstantModel(atoms, self).get_force_constants()
