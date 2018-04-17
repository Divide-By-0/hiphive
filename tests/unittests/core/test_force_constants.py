import unittest
import tempfile
import numpy as np

from ase.build import bulk
from hiphive import ForceConstants


class TestStructureContainer(unittest.TestCase):
    """
    Unittest class for ForceConstants.
    """

    def __init__(self, *args, **kwargs):
        super(TestStructureContainer, self).__init__(*args, **kwargs)

        # setup dummy cluster_groups and fc_list and fc_dict
        cluster_groups = [[(0, 0), (1, 1), (2, 2), (3, 3)],
                          [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)],
                          [(0, 1, 1), (1, 2, 2), (2, 3, 3)]]
        fc_list = [np.random.random((3, 3)),
                   np.random.random((3, 3)),
                   np.random.random((3, 3, 3))]
        fc_dict = {}
        for c_list, fc in zip(cluster_groups, fc_list):
            for c in c_list:
                fc_dict[c] = fc

        self.orders = list(set([len(c_list[0]) for c_list in cluster_groups]))
        self.cluster_groups = cluster_groups
        self.fc_list = fc_list
        self.fc_dict = fc_dict
        self.atoms = bulk('Al', 'fcc', a=4.0).repeat((2, 2, 1))

    def setUp(self):
        """ Create an new ForceConstants from cluster_groups and fc_list. """
        self.sc = ForceConstants(cluster_groups=self.cluster_groups,
                                 fc_list=self.fc_list,
                                 atoms=self.atoms)

    def test_init(self):
        """
        Test initializing ForceConstants.
        """

        # initialize via cluster_groups and fc_list
        fcs = ForceConstants(cluster_groups=self.cluster_groups,
                             fc_list=self.fc_list, atoms=self.atoms)
        self.assertIsInstance(fcs, ForceConstants)
        self.assertEqual(fcs.orders, self.orders)

        # initialize via fc_dict
        fcs = ForceConstants(fc_dict=self.fc_dict, atoms=self.atoms)
        self.assertIsInstance(fcs, ForceConstants)
        self.assertEqual(fcs.orders, self.orders)

    def test_setup_atoms(self):
        """
        Test setup_atoms
        """
        pass

    def test_setup_fc_dict(self):
        """
        Test setup_fc_dict
        """
        pass

if __name__ == '__main__':
    unittest.main()
