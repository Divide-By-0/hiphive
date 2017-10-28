import math
import numpy as np


class FCMCalculator:
    '''
    This class provides a calculator object, which allows one to readily
    evaluate the forces given a set of displacements. A force constant model
    (FCM) must be provided for initialization. The FCM parameters can be easily
    changed using the :func:`set_parameters` method.

    Attributes
    -----------
    fcm : :class:`ForceConstantModel` object
        input force constant model
    '''

    def __init__(self, fcm):
        self.rotated_displacements = np.zeros((len(fcm.atom_list),3))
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
            prefactor = -1 / np.prod(list(map(math.factorial, counts)))
            new_orbit['prefactor'] = prefactor
            new_orbit['order'] = orbit.order
            new_orbit['orientation_families'] = []
            new_orbit['parameters'] = orbit.parameters
            for of in orbit.orientation_families:
                new_orientation_family = {}
                new_orientation_family['eigentensors'] = of.eigentensors
                new_orientation_family['force_constant'] = \
                        np.zeros((3,) * orbit.order)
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
        self._calc_forces_dry_run()

    def set_parameters(self, parameters):
        '''Set the parameters of the force constant model.

        Parameters
        ----------
        parameters : list
            new set of parameters
        '''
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
                of['force_constant'][:] = fc

    def calc_forces(self, displacements):
        '''Calculate the forces given a set of atomic displacements.

        Parameters
        ----------
        displacements : list of 3-dimensional vectors
            the atomic displacements

        Returns
        -------
        list of 3-dimensional vectors
            the atomic forces
        '''
        self.rotated_displacements[:] = np.dot(self.alignment_rotation,
                                       displacements.T).T
        F = np.zeros(displacements.shape)
        for orbit in self.orbits:
            if np.allclose(orbit['parameters'], 0):
                continue
            positions = orbit['positions']
            for of in orbit['orientation_families']:
                for cluster, prefactors, tensors in \
                        zip(of['clusters'], of['prefactors'],
                                of['contraction_tensors']):
                    for pos, prefac, tens in zip(positions, prefactors, tensors):
                        F[cluster[pos], :] += prefac * np.einsum(*tens)
        return np.dot(np.linalg.inv(self.alignment_rotation), F.T).T

    def _calc_forces_dry_run(self):
        for orbit in self.orbits:
            positions = orbit['positions']
            counts = orbit['counts']
            prefactor = orbit['prefactor']
            order = orbit['order']
            tensors = [None] * (2 * order)
            tensors[1] = list(range(order))
            for of in orbit['orientation_families']:
                fc = of['force_constant']
                of['prefactors'] = []
                of['contraction_tensors'] = []
                for cluster in of['clusters']:
                    of['prefactors'].append([])
                    of['contraction_tensors'].append([])
                    for pos, count in zip(positions, counts):
                        tensors[0] = fc
                        tensor_enum = 2
                        for i in range(order):
                            if i == pos:
                                continue
                            tensors[tensor_enum] = \
                                self.rotated_displacements[cluster[i]]
                            tensors[tensor_enum + 1] = [i]
                            tensor_enum += 2
                        of['prefactors'][-1].append(prefactor * count)
                        of['contraction_tensors'][-1].append(tensors.copy())


