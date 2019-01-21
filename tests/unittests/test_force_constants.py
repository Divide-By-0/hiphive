import unittest
import tempfile
import numpy as np

from itertools import product, combinations_with_replacement
from ase.build import bulk
from hiphive import ClusterSpace, ForceConstantPotential, ForceConstants
from hiphive.force_constants import SortedForceConstants, RawForceConstants
from hiphive.force_constants import symbolize_force_constant


def generate_random_force_constant(cluster, symmetric):
    """ Helper function for generating random force constant tensors. """
    shape = (3, ) * len(cluster)
    if symmetric:
        from hiphive.core.eigentensors import init_ets_from_label_symmetry
        fc = np.zeros(shape)
        for et in init_ets_from_label_symmetry(cluster):
            fc += et * np.random.random()
    else:
        fc = np.random.random((shape))
    return fc


class TestSortedForceConstants(unittest.TestCase):
    """
    Unittest class for SortedForceConstants.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # supercell
        self.supercell = bulk('Al', 'fcc', a=4.0).repeat((2, 2, 1))
        self.n_atoms = len(self.supercell)

        # setup dummy fc_dict
        self.pairs = list(combinations_with_replacement(range(self.n_atoms), r=2))
        self.triplets = list(combinations_with_replacement(range(self.n_atoms), r=3))
        fc_dict = dict()
        for cluster in self.pairs + self.triplets:
            fc_dict[cluster] = generate_random_force_constant(cluster, True)
        self.fc_dict = fc_dict

    def setUp(self):
        self.fcs = SortedForceConstants(self.fc_dict, self.supercell)

    def shortDescription(self):
        """ Prevents unittest from printing docstring in test cases. """
        return None

    def test_init(self):
        """ Test initializing SortedForceConstants. """

        # initialze with sorted fc_dict
        fcs = SortedForceConstants(self.fc_dict, self.supercell)
        self.assertIsInstance(fcs, ForceConstants)
        self.assertIsInstance(fcs, SortedForceConstants)

        # initialize with unsorted fc_dict
        fc_dict = self.fc_dict.copy()
        fc_dict[(1, 0)] = np.random.random((3, 3))
        with self.assertRaises(ValueError):
            SortedForceConstants(fc_dict, self.supercell)

        # initialize with cluster larger than number of atoms in supercell
        fc_dict = self.fc_dict.copy()
        fc_dict[0, self.n_atoms] = np.random.random((3, 3))
        with self.assertRaises(ValueError):
            SortedForceConstants(fc_dict, self.supercell)

        # initialize with negative cluster
        fc_dict = self.fc_dict.copy()
        fc_dict[-1, 0] = np.random.random((3, 3))
        with self.assertRaises(ValueError):
            SortedForceConstants(fc_dict, self.supercell)

    def test_getitem(self):
        """ Test dunder getitem. """

        # pairs
        for pair in self.pairs:

            # check sorted pair
            fc_target = self.fc_dict[pair]
            np.testing.assert_almost_equal(self.fcs[pair], fc_target)

            # check transposed pair
            pair2 = tuple(reversed(pair))
            np.testing.assert_almost_equal(self.fcs[pair2], fc_target.T)

        # triplets
        for triplet in self.triplets:

            # check sorted triplet
            fc_target = self.fc_dict[triplet]
            np.testing.assert_almost_equal(self.fcs[triplet], fc_target)

            # TODO: check transposed triplet

    def test_orders_property(self):
        """ Test orders property. """
        self.assertEqual(self.fcs.orders, [2, 3])


class TestRawForceConstants(unittest.TestCase):
    """
    Unittest class for RawForceConstants.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # supercell
        self.supercell = bulk('Al', 'fcc', a=4.0).repeat((2, 2, 1))
        self.n_atoms = len(self.supercell)

        # setup dummy fc_dict
        self.pairs = list(product(range(self.n_atoms), repeat=2))
        self.triplets = list(product(range(self.n_atoms), repeat=3))
        fc_dict = dict()
        for pair in self.pairs:
            fc_dict[pair] = np.random.random((3, 3))
        for triplet in self.triplets:
            fc_dict[triplet] = np.random.random((3, 3, 3))

        self.fc_dict = fc_dict

    def setUp(self):
        self.fcs = RawForceConstants(self.fc_dict, self.supercell)

    def shortDescription(self):
        """ Prevents unittest from printing docstring in test cases. """
        return None

    def test_init(self):
        """ Test initializing RawForceConstants. """

        # initialze with fc_dict
        fcs = RawForceConstants(self.fc_dict, self.supercell)
        self.assertIsInstance(fcs, ForceConstants)
        self.assertIsInstance(fcs, RawForceConstants)

    def test_getitem(self):
        """ Test dunder getitem. """

        for cluster in self.pairs + self.triplets:
            fc_target = self.fc_dict[cluster]
            np.testing.assert_almost_equal(self.fcs[cluster], fc_target)

    def test_orders_property(self):
        """ Test orders property. """
        self.assertEqual(self.fcs.orders, [2, 3])


class TestForceConstants(unittest.TestCase):
    """
    Unittest class for ForceConstants.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.supercell = bulk('Al', 'fcc').repeat(4)
        self.n_atoms = len(self.supercell)

        cs2 = ClusterSpace(self.supercell, [5.0])
        cs3 = ClusterSpace(self.supercell, [5.0, 4.0])
        fcp2 = ForceConstantPotential(cs2, np.random.random(cs2.n_dofs))
        fcp3 = ForceConstantPotential(cs3, np.random.random(cs3.n_dofs))
        self.fcs3 = fcp3.get_force_constants(self.supercell)
        self.fcs2 = fcp2.get_force_constants(self.supercell)

    def shortDescription(self):
        """ Prevents unittest from printing docstring in test cases."""
        return None

    def test_get_fc_array(self):
        """ Test get_fc_array """

        # assert ValueError for unavaible orders
        not_available = set(range(10)) - set(self.fcs3.orders)
        for order in not_available:
            with self.assertRaises(ValueError):
                self.fcs3.get_fc_array(order=order)

        # check shape is ok for available orders
        for order in self.fcs3.orders:
            fc_array = self.fcs3.get_fc_array(order=order)
            target_shape = (self.n_atoms,) * order + (3,) * order
            self.assertSequenceEqual(fc_array.shape, target_shape)

    def test_from_arrays(self):
        """ Test initalization via arrays. """

        # Unsorted arrays
        fc2_array = np.random.random((self.n_atoms, self.n_atoms, 3, 3))
        fc3_array = np.random.random((self.n_atoms, self.n_atoms, self.n_atoms, 3, 3, 3))

        fcs = ForceConstants.from_arrays(self.supercell, fc2_array, fc3_array)
        self.assertEqual(fcs.orders, [2, 3])

        fcs = ForceConstants.from_arrays(self.supercell, fc2_array)
        self.assertEqual(fcs.orders, [2])

        fcs = ForceConstants.from_arrays(self.supercell, fc3_array=fc3_array)
        self.assertEqual(fcs.orders, [3])

        # Sorted arrays
        # TODO : Added sorted fc3_array
        fc2_array = np.zeros((self.n_atoms, self.n_atoms, 3, 3))
        for pair in combinations_with_replacement(range(self.n_atoms), r=2):
            pair2 = tuple(reversed(pair))
            fc2_pair = generate_random_force_constant(pair, True)
            fc2_array[pair] = fc2_pair
            fc2_array[pair2] = fc2_pair.T

        fcs = ForceConstants.from_arrays(self.supercell, fc2_array)
        self.assertEqual(fcs.orders, [2])
        self.assertIsInstance(fcs, SortedForceConstants)



#class TestForceConstants(unittest.TestCase):
#    """
#    Unittest class for ForceConstants.
#    """
#
#    def shortDescription(self):
#        """Prevents unittest from printing docstring in test cases."""
#        return None
#
#    def setUp(self):
#        """ Create an new ForceConstants from cluster_groups and fc_list. """
#        self.fcs = ForceConstants(cluster_groups=self.cluster_groups,
#                                  fc_list=self.fc_list,
#                                  atoms=self.atoms)
#
#    def test_init(self):
#        """
#        Test initializing ForceConstants.
#        """
#
#        # initialize via cluster_groups and fc_list
#        fcs = ForceConstants(cluster_groups=self.cluster_groups,
#                             fc_list=self.fc_list, atoms=self.atoms)
#        self.assertIsInstance(fcs, ForceConstants)
#        self.assertEqual(fcs.orders, self.orders)
#
#        # initialize via fc_dict
#        fcs = ForceConstants(fc_dict=self.fc_dict, atoms=self.atoms)
#        self.assertIsInstance(fcs, ForceConstants)
#        self.assertEqual(fcs.orders, self.orders)
#
#    def test_set_up_atoms(self):
#        """
#        Test set_up_atoms
#        """
#
#        # no atoms object
#        self.fcs._set_up_atoms(None)
#        self.assertSequenceEqual(set(range(self.natoms)),
#                                 self.fcs._allowed_atoms)
#        self.assertIsNone(self.fcs._atoms)
#
#        # with atoms object1
#        self.fcs._set_up_atoms(self.atoms)
#        self.assertSequenceEqual(set(range(self.natoms)),
#                                 self.fcs._allowed_atoms)
#        self.assertEqual(self.fcs._atoms, self.atoms)
#
#    def test_set_up_fc_dict(self):
#        """
#        TODO: Unclear how this should work
#        """
#        pass
#
#    def test_get_fc_array(self):
#        """
#        Test get_fc_array
#        """
#
#        # assert ValueError for unavaible orders
#        not_available = set(range(10)) - set(self.orders)
#        for order in not_available:
#            with self.assertRaises(ValueError):
#                self.fcs.get_fc_array(order=order)
#
#        # check shape is ok for available orders
#        for order in self.orders:
#            fc_array = self.fcs.get_fc_array(order=order)
#            target_shape = (self.natoms,) * order + (3,) * order
#            self.assertSequenceEqual(fc_array.shape, target_shape)
#
#    def test_get_fc_dict(self):
#        """
#        TODO
#        """
#        pass
#
#    def test_getitem(self):
#        """
#        TODO
#        """
#        pass
#
#    def test_len(self):
#        """
#        Test dunder len
#        """
#        self.assertEqual(len(self.fcs._fc_dict), len(self.fcs))
#
#    def test_write_and_read(self):
#        """
#        Test the write and read functionality.
#        """
#
#        # save
#        temp_file = tempfile.TemporaryFile()
#        self.fcs.write(temp_file)
#
#        # read
#        temp_file.seek(0)
#        fcs_read = ForceConstants.read(temp_file)
#
#        # check
#        self.assertEqual(str(self.fcs), str(fcs_read))
#        self.assertSequenceEqual(self.fcs.clusters, fcs_read.clusters)
#        for c in self.fcs.clusters:
#            np.testing.assert_almost_equal(self.fcs[c], fcs_read[c])
#
#    def test_assert_acoustic_sum_rules(self):
#        """
#        Test assert_acoustic_sum_rules.
#        """
#
#        # make fc2 for which all sum rules are enforced
#        fc2_array = np.zeros((10, 10, 3, 3))
#        for i in range(10):
#            for j in range(i, 10):
#                fc2_ij = np.random.random((3, 3))
#                fc2_array[i, j] = fc2_ij
#                fc2_array[j, i] = fc2_ij.T
#            fc2_array[i, i] = np.zeros((3, 3))
#            fc2_array[i, i] = - np.sum(fc2_array[i], axis=0)
#
#        # check that assert sum rules passes
#        fc2_dict = fc_array_to_dict(fc2_array)
#        fcs = ForceConstants(fc2_dict)
#        fcs.assert_acoustic_sum_rules()
#
#        # make fc2 for which all sum rules are enforced
#        fc2_dict[(0, 0)] += 0.2
#        fcs = ForceConstants(fc2_dict)
#        # check that assert rum rules raises AssertionError
#        with self.assertRaises(AssertionError):
#            fcs.assert_acoustic_sum_rules()
#
#    def test_compute_gamma_frequencies(self):
#        """
#        Test compute_gamma_frequencies function.
#        """
#        freqs = compute_gamma_frequencies(self.fcs, self.atoms.get_masses())
#        self.assertEqual(len(freqs), 3 * self.natoms)
#
#    def test_symbolize_force_constants(self):
#        """
#        Test symbolize_force_constant function.
#        """
#
#        # test with diagonal second order fc
#        fc2 = np.array([[2.2, 0, 0], [0, 2.2, 0], [0, 0, 2.2]])
#        fc2_sym = symbolize_force_constant(fc2)
#        for i in range(3):
#            # diagonal elements
#            self.assertEqual('a', fc2_sym[i][i])
#            for j in set(range(3))-set([i]):
#                # off diagonal elements
#                self.assertEqual(0, fc2_sym[i][j])
#
#        # test with negative value
#        fc2 = np.array([[1, 2, 3], [0, 0, 0], [-1, -2, -3]])
#        fc2_sym = symbolize_force_constant(fc2)
#        for i in range(3):
#                self.assertEqual('-' + fc2_sym[0][i], fc2_sym[2][i])
#                self.assertEqual(0, fc2_sym[1][i])
#
#


if __name__ == '__main__':
    unittest.main()
