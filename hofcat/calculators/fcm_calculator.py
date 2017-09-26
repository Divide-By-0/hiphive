import math
import numpy as np


class FCMCalculator:
    def __init__(self, fcm):
        self.alignment_rotation = fcm.alignment_rotation
        self.orbits = []
        for orbit in fcm.orbits:
            new_orbit = {}
            cluster = fcm.cluster_list[orbit.prototype_index]
            perm = fcm.permutations[orbit.orientation_families[0].
                                    permutation_indices[0]]
            inv_perm = np.argsort(perm)
            _, pos, counts = np.unique(np.array(cluster)[inv_perm],
                                       return_index=True, return_counts=True)
            new_orbit['positions'] = pos
            new_orbit['counts'] = counts
            prefactor = -1/np.prod(list(map(math.factorial, counts)))
            new_orbit['prefactor'] = prefactor
            new_orbit['order'] = orbit.order
            new_orbit['orientation_families'] = []
            new_orbit['parameters'] = orbit.parameters
            for of in orbit.orientation_families:
                new_orientation_family = {}
                new_orientation_family['eigentensors'] = of.eigentensors
                new_orientation_family['force_constant'] = None
                new_orientation_family['clusters'] = []
                for cluster_index, perm_index in zip(of.cluster_indices,
                                                     of.permutation_indices):
                    cluster = fcm.cluster_list[cluster_index]
                    perm = fcm.permutations[perm_index]
                    new_cluster = np.array(cluster)[np.argsort(perm)]
                    new_orientation_family['clusters'].append(new_cluster)
                new_orbit['orientation_families'].append(
                        new_orientation_family)
            self.orbits.append(new_orbit)
        self.set_parameters(fcm.parameters)

    def set_parameters(self, parameters):
        self.parameters = parameters
        i = 0
        for orbit in self.orbits:
            for j in range(len(orbit['parameters'])):
                orbit['parameters'][j] = parameters[i]
                i += 1
            for of in orbit['orientation_families']:
                fc = np.zeros((3,) * orbit['order'])
                for et, a in zip(of['eigentensors'], orbit['parameters']):
                    fc += et * a
                of['force_constant'] = fc

    def calc_forces(self, displacements):
        rotated_displacements = np.dot(self.alignment_rotation,
                                       displacements.T).T
        F = np.zeros(displacements.shape)
        for orbit in self.orbits:
            if np.allclose(orbit['parameters'], 0):
                continue
            positions = orbit['positions']
            counts = orbit['counts']
            prefactor = orbit['prefactor']
            order = orbit['order']
            tensors = [None]*(2*order)
            tensors[1] = list(range(order))
            for of in orbit['orientation_families']:
                fc = of['force_constant']
                for cluster in of['clusters']:
                    for pos, count in zip(positions, counts):
                        tensors[0] = fc
                        tensor_enum = 2
                        for i in range(order):
                            if i == pos:
                                continue
                            tensors[tensor_enum] = \
                                rotated_displacements[cluster[i]]
                            tensors[tensor_enum + 1] = [i]
                            tensor_enum += 2
                        F[cluster[pos], :] += (prefactor
                                               * count
                                               * np.einsum(*tensors))
        return np.dot(np.linalg.inv(self.alignment_rotation), F.T).T
