import unittest
import tempfile

import numpy as np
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
        cutoffs = [5.0]
        prim = bulk('Al', 'fcc', a=4.05)
        self.cs = ClusterSpace(prim, cutoffs)

        # setup supercells
        supercell = prim.repeat(4)
        calc = EMT()
        rattled_structures = []
        for i in range(5):
            atoms = supercell.copy()
            atoms.set_calculator(calc)
            atoms.rattle(0.05, seed=i)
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
        """
        Test that initializing StructureContainer
        """
        # empty
        sc = StructureContainer(self.cs)
        self.assertIsInstance(sc, StructureContainer)

        # with FitStructures
        fs_list = [FitStructure(atoms) for atoms in self.rattled_structures]
        sc = StructureContainer(self.cs, fs_list)
        self.assertIsInstance(sc, StructureContainer)

    def test_len(self):
        """
        Test dunder len
        """
        for structure in self.rattled_structures:
            self.sc.add_structure(structure, compute_fit_matrix=False)
            self.assertEqual(len(self.sc), len(self.sc._structure_list))

    def test_getitem(self):
        """
        Test dunder getitem
        """
        for i, structure in enumerate(self.rattled_structures):
            self.sc.add_structure(structure, compute_fit_matrix=False)
            fs = self.sc[i]
            self.assertEqual(fs.atoms, structure)

    def test_data_shape(self):
        """
        Test data_shape property
        """
        structure = self.rattled_structures[0]
        self.assertIsNone(self.sc.data_shape)
        self.sc.add_structure(structure, compute_fit_matrix=True)
        target_shape = (3 * len(structure), self.cs.number_of_dofs)
        self.assertEqual(self.sc.data_shape, target_shape)

    def test_cluster_space(self):
        """
        Test cluster_space property
        """
        self.assertEqual(str(self.sc.cluster_space), str(self.cs))

    def test_get_structure_indices(self):
        """
        Test get structure indices via user tag
        """
        tags = ['group-1', 'group-2']
        groups = [[0, 1, 2], [3, 4]]
        for group, tag in zip(groups, tags):
            for i in group:
                structure = self.rattled_structures[i]
                self.sc.add_structure(structure, user_tag=tag,
                                      compute_fit_matrix=False)

        for target_group, tag in zip(groups, tags):
            group = self.sc.get_structure_indices(tag)
            self.assertEqual(target_group, group)

    def test_write_and_read(self):
        """
        Test the write and read functionality
        """

        # save
        temp_file = tempfile.TemporaryFile()
        for i, structure in enumerate(self.rattled_structures):
            self.sc.add_structure(structure, user_tag='tag-{}'.format(i),
                                  compute_fit_matrix=True)
        self.sc.save_to_file(temp_file)

        # read with fit matrices
        temp_file.seek(0)
        sc_read = StructureContainer.load_from_file(temp_file)

        # check
        self.assertEqual(str(sc_read), str(self.sc))
        M, f = self.sc.get_fit_data()
        M_read, f_read = sc_read.get_fit_data()
        np.testing.assert_almost_equal(M, M_read)
        np.testing.assert_almost_equal(f, f_read)

        # read without fit matrices
        temp_file.seek(0)
        sc_read = StructureContainer.load_from_file(temp_file,
                                                    ignore_fit_matrices=True)
        temp_file.close()
        self.assertEqual(str(self.sc._cs), str(sc_read._cs))
        self.assertIsNone(sc_read.data_shape)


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
