
import unittest
import tempfile

from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from hiphive import ClusterSpace, StructureContainer
from hiphive.core.structure_container import FitStructure


class TestStructureContainer(unittest.TestCase):
    """
    Test of StructureContainer
    """

    def __init__(self, *args, **kwargs):
        super(TestStructureContainer, self).__init__(*args, **kwargs)
        # setup ClusterSpace
        cutoffs = [5.0, 4.0]
        prim = bulk('Al', 'fcc', a=4.05)
        self.cs = ClusterSpace(prim, cutoffs)

        # setup supercells
        supercell = prim.repeat(4)
        calc = EMT()
        rattled_structures = []
        for _ in range(5):
            atoms = supercell.copy()
            atoms.set_calculator(calc)
            atoms.rattle(0.05)
            forces = atoms.get_forces()
            displacements = atoms.positions - supercell.positions
            atoms.positions = supercell.get_positions()
            atoms.calc = None
            atoms.new_array('displacements', displacements)
            atoms.new_array('forces', forces)
            rattled_structures.append(atoms)
        self.rattled_structures = rattled_structures

    def setUp(self):
        """ Create an empty StructureContainer """
        self.sc = StructureContainer(self.cs)

    def test_init(self):
        """ Test that initializing StructureContainer with and without
        FitStructures works.
        """
        # empty 
        sc = StructureContainer(self.cs)
        self.assertIsInstance(sc, StructureContainer)

        # with fs
        fs_list = [FitStructure(atoms) for atoms in self.rattled_structures]
        sc = StructureContainer(self.cs, fs_list)
        self.assertIsInstance(sc, StructureContainer)


def suite():
    test_classes_to_run = [TestStructureContainer]
    suites_list = []
    for test_class in test_classes_to_run:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_class)
        suites_list.append(suite)
    test_suite = unittest.TestSuite(suites_list)
    return test_suite


if __name__ == '__main__':
    unittest.main()
