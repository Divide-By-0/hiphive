import unittest
from ase.build import bulk
from hiphive import ClusterSpace


class TestClusterSpace(unittest.TestCase):
    """
    Unittest class for ClusterSpace.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def test_init_with_nonpbc(self):
        """
        Tests that initializing of ClusterSpace with non pbc structure fails.
        """
        cutoffs = [5.0]
        prim = bulk('Al', 'fcc', a=4.05)

        # run with pbc
        ClusterSpace(prim, cutoffs)

        # all pbc false
        with self.assertRaises(ValueError):
            prim_tmp = prim.copy()
            prim_tmp.pbc = False
            ClusterSpace(prim_tmp, cutoffs)

        # pbc false in one direction
        with self.assertRaises(ValueError):
            prim_tmp = prim.copy()
            prim_tmp.pbc = [1, 0, 1]
            ClusterSpace(prim_tmp, cutoffs)


if __name__ == '__main__':
    unittest.main()
