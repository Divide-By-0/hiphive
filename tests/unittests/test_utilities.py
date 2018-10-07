import unittest
import numpy as np

from ase.build import bulk
from hiphive.utilities import get_wrapped_displacements


class TestUtilities(unittest.TestCase):
    """
    Unittest class for utility functions.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def test_wrapped_displacements(self):
        """
        Test get wrapped displacements function
        """
        for symbol in ['Al', 'Ti', 'Si']:
            atoms = bulk(symbol).repeat(4)
            ideal_positions = atoms.get_positions()

            atoms.rattle(1.0)  # This causes atoms to go outside cell
            ref_disps = atoms.positions - ideal_positions

            atoms.wrap()
            disps = get_wrapped_displacements(
                atoms.positions, ideal_positions, atoms.cell)
            np.testing.assert_almost_equal(ref_disps, disps)


if __name__ == '__main__':
    unittest.main()
