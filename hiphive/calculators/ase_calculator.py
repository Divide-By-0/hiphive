import numpy as np
import math

from ase.calculators.calculator import Calculator, all_changes
from ase.geometry import find_mic


class ASECalculator(Calculator):
    '''This class provides an ASE calculator that can be used in conjunction
    with integrators and optimizers with the `atomic simulation environment
    (ASE) <https://wiki.fysik.dtu.dk/ase/index.html>`_. To initialize an object
    of this class one must provide the ideal atomic configuration along with a
    compatible force constant model.

    Attributes
    -----------
    ideal_atoms : ASE Atoms object
        ideal (reference) configuration (i.e. without displacements)
    fc_dict: dict
        force constants in the form of a dictionary where the keys are atomic
        indices in a cluster and the values are the respecitive force
        constants. The clusters must be sorted without duplets.
    '''

    implemented_properties = ['energy', 'forces']

    def __init__(self, ideal_atoms, fc_dict):
        Calculator.__init__(self)
        self.ideal_atoms = ideal_atoms.copy()

        self.force_constants = []
        self.unique_representation = []
        self.multiplicities = []
        self.clusters = []
        self.clusters = []
        for cluster, fc in fc_dict.items():
            assert cluster == tuple(sorted(cluster))
            assert cluster not in self.clusters
            self.clusters.append(cluster)
            assert fc.shape == (3,) * len(cluster)
            self.force_constants.append(fc)
            unique = np.unique(cluster, return_index=True, return_counts=True)
            self.unique_representation.append(unique)
            multiplicity = np.prod(list(map(math.factorial, unique[2])))
            self.multiplicities.append(multiplicity)

    def calculate(self, atoms=None, properties=['energy'],
                  system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        self.__check_atoms()
        self.__compute_displacements()

        if 'forces' in properties or 'energy' in properties:
            E, forces = self.compute_energy_and_forces()
            self.results['forces'] = forces
            self.results['energy'] = E

    def __check_atoms(self):
        '''Check that the atomic configuration, with which the calculator is
        associated, is compatible with the ideal configuration provided during
        initialization.'''
        assert len(self.atoms) == len(self.ideal_atoms)
        assert all(self.atoms.numbers == self.ideal_atoms.numbers)

    def __compute_displacements(self):
        '''Evaluate the atomic displacements between the current and the ideal
        (reference) configuration.'''
        displacements = []
        for pos, ideal_pos in zip(self.atoms.positions,
                                  self.ideal_atoms.positions):
            v_ij = np.array([pos - ideal_pos])
            displacements.append(find_mic(v_ij, self.atoms.cell,
                                          pbc=True)[0][0])
        self.displacements = np.array(displacements)

    def compute_energy_and_forces(self):
        '''Compute energy and forces.

        Returns
        -------
        float, list of 3-dimensional vectors
            energy and forces
        '''

        E = 0.0
        forces = np.zeros((len(self.atoms), 3))
        for unique_repr, fc, multiplicity, cluster in \
                zip(self.unique_representation, self.force_constants,
                    self.multiplicities, self.clusters):
            order = len(cluster)
            Q = [fc, list(range(order))]
            for index, pos, count in zip(*unique_repr):
                q = []
                for i, a in enumerate(cluster):
                    if i == pos:
                        continue
                    q.append(self.displacements[a])
                    q.append((i,))
                force = - count / multiplicity * np.einsum(*Q, *q)
                E += - np.dot(self.displacements[index], force) / order
                forces[index] += force
        return E, forces
