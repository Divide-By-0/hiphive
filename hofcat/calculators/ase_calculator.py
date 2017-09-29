import numpy as np
import math

from ase.calculators.calculator import Calculator, all_changes
from ase.geometry import find_mic


class ASECalculator(Calculator):
    """
    ForceConstant calculator class

    Attributes
    -----------
    ideal_atoms: ase-Atoms
        ideal atoms object
    fc_dict: dict
        keys are atomic indices in a cluster, values are their respecitive fc

    """

    implemented_properties = ['energy', 'forces']

    def __init__(self, ideal_atoms, fc_dict):
        Calculator.__init__(self)
        self.ideal_atoms = ideal_atoms.copy()
        self.fc_dict = fc_dict

    def calculate(self, atoms=None, properties=['energy'],
                  system_changes=all_changes):

        Calculator.calculate(self, atoms, properties, system_changes)
        self.check_atoms()
        self.compute_displacements()

        if 'forces' in properties or 'energy' in properties:
            E, forces = self.compute_energy_and_forces()
            self.results['forces'] = forces
            self.results['energy'] = E

    def check_atoms(self):
        """ check that atoms corresponds to the ideal atoms """
        assert len(self.atoms) == len(self.ideal_atoms)
        assert all(self.atoms.numbers == self.ideal_atoms.numbers)

    def compute_displacements(self):
        displacements = []
        for pos, ideal_pos in zip(self.atoms.positions, self.ideal_atoms.positions):
            v_ij = np.array([pos - ideal_pos])
            displacements.append(find_mic(v_ij, self.atoms.cell, pbc=True)[0][0])
        self.displacements = np.array(displacements)

    def compute_energy_and_forces(self):
        """ Compute energy and forces """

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
            E += energy_prefac * np.dot(contraction, self.displacements[cluster[0]])

        return E, forces
