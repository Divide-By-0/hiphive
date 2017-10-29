import math
import numpy as np
import numba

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
        v = d[cluster[i],:]
        tvl(fc, v, order - i)
        i += 1
    for r in range(pos + 1, order):
        v = d[cluster[i],:]
        tvr(fc, v, order - i)
        i += 1
    f[0] = fc[0] * prefac
    f[1] = fc[1] * prefac
    f[2] = fc[2] * prefac

@numba.jit(nopython=True)
def reset_fc_tmp(fc_tmp, fc, order):
    for i in range(order**3):
        fc_tmp[i] = fc[i]

@numba.jit(nopython=True)
def update_F(F,f,i):
    F[i,0] += f[0]
    F[i,1] += f[1]
    F[i,2] += f[2]

@numba.jit(nopython=True)
def func(positions, prefactors, numbers,
         fc_tmp, fc, order,
         disps,
         cluster, f, F):
    for i in range(numbers):
        pos = positions[i]
        prefac = prefactors[i]
        reset_fc_tmp(fc_tmp, fc, order)
        contraction(fc, disps,
                    cluster, pos, order, prefac, f)
        update_F(F, f, cluster[pos])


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
            prefactor = -1 / np.prod(list(map(math.factorial, counts)))
            new_orbit['prefactors'] = \
                    np.array([prefactor * c for c in counts])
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
        f = np.zeros(3)
        for orbit in self.orbits:
            if np.allclose(orbit['parameters'], 0):
                continue
            order = orbit['order']
            positions = orbit['positions']
            prefactors = orbit['prefactors']
            for of in orbit['orientation_families']:
                fc = of['force_constant'].flatten()
                fc_tmp = fc.copy()
                for cluster in of['clusters']:
                    func(positions, prefactors, len(prefactors),
                         fc_tmp, fc, order,
                         self.rotated_displacements,
                         cluster, f, F)

#                    for pos, prefac in zip(positions, prefactors):
#                        reset_fc_tmp(fc_tmp, fc, order)
#                        contraction(fc, self.rotated_displacements,
#                                    cluster, pos, order, prefac, f)
#                        update_F(F, f, cluster[pos])
        return np.dot(np.linalg.inv(self.alignment_rotation), F.T).T



         


