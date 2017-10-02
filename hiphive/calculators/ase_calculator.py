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
        indices in a cluster and the values are the respecitive force constants
    '''

    implemented_properties = ['energy', 'forces']

    def __init__(self, ideal_atoms, fc_dict):
        Calculator.__init__(self)
        self.ideal_atoms = ideal_atoms.copy()
        self.fc_dict = fc_dict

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

        for cluster, fc in self.fc_dict.items():
            order = len(cluster)
            force_prefac = 1.0 / math.factorial(order-1)
            energy_prefac = force_prefac / order
            # setup einsum
            q = [fc, list(range(len(cluster)))]
            for i, atom_index in enumerate(cluster[1:]):
                q.append(self.displacements[atom_index])
                q.append([i+1])

            # compute einsum
            contraction = np.einsum(*q)
            forces[cluster[0]] -= force_prefac * contraction
            E += energy_prefac * np.dot(contraction,
                                        self.displacements[cluster[0]])
        return E, forces
