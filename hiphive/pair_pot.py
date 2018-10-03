import numpy as np

from hiphive.force_constant_model import ForceConstantModel

def calc_force(a0, a1, displacements, atoms, params):
    R01 = atoms.get_distance(a0, a1, mic=True, vector=True)
    u0 = displacements[a0]
    u1 = displacements[a1]
    R01_prim = R01 + u1 - u0
    R01_prim_norm = np.linalg.norm(R01_prim)
    v = R01_prim / R01_prim_norm
    dr = R01_prim_norm - np.linalg.norm(R01)
    f0 = 0
    for n, p in enumerate(params):
        f0 += p * dr**(n+1)
    f0 = v * f0
    f1 = -f0
    return f0, f1

class PairPot:
    """
    order defines a pair interaction polynomial, defaults to harmonic

    from hiphive.pair_pot import PairPot as PP
    pp = PP(cs, order, cutoff, atoms)
    M = pp.get_fit_matrix(displacements)
    pp.set_parameters(params)
    F = pp.get_forces(displacements)
    """
    def __init__(self, cs, order=1, cutoff, atoms=None):
        self._cs = cs
        if atoms is None:
            self._fcm = None
        else:
            self._fcm = ForceConstantModel(cs, atoms)
        self._order = order
        self._cutoff = cutoff
        self._parameters = dict()
        self._build()
    def _build(self):
        cs = self._cs
        for i, orbit in enumerate(cs._orbits):
            cluster = cs._cluster_list[orbit.prototype_index]
            if not (len(cluster) == 2 and len(set(cluster)) == 2):
                continue
            a0 = cs._atom_list[cluster[0]]
            a1 = cs._atom_list[cluster[1]]
            p0 = a0.pos(cs._prim.basis, cs._prim.cell)
            p1 = a1.pos(cs._prim.basis, cs._prim.cell)
            if np.linalg.norm(p0 - p1) > self._cutoff:
                continue
            self._parameters[i] = np.zeros(self._order)
    def set_parameters(self, parameters):
        k = 0
        for i, params in self._parameters.items():
            for j in range(len(self._parameters[i])):
                self._parameters[i][j] = parameters[k]
                k += 1
    def get_parameters(self):
        parameters = []
        for index in self._parameters:
            parameters.extend(list(self._parameters[index]))
        return np.array(parameters)
    def get_forces(self, displacements):
        F = np.zeros(displacements.shape)
        for i, orbit in enumerate(self._fcm.orbits):
            if i not in self._parameters:
                continue
            params = self._parameters[i]
            for of in orbit.orientation_families:
                for ci in of.cluster_indices:
                    cluster = self._fcm.cluster_list[ci]
                    f0, f1 = calc_force(*cluster, displacements,
                                        self._fcm.atoms, params)
                    F[cluster[0]] += f0
                    F[cluster[1]] += f1
        return F

    def get_fit_matrix(self, displacements, atoms=None):
        if not (atoms is None):
            self._fcm = ForceConstantModel(atoms, self._cs)
        old_params =self.get_parameters()
        cols = len(old_params)
        rows = len(self._fcm.atoms) * 3
        M = np.zeros((rows, cols))
        for i in range(cols):
            params = np.zeros(cols)
            params[i] = 1.0
            self.set_parameters(params)
            F = self.get_forces(displacements)
            M[:, i] = F.flat
        self.set_parameters(old_params)
        return M
