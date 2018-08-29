import numpy as np
import tempfile
import unittest

from ase.build import bulk
from hiphive import ClusterSpace, ForceConstantPotential


class TestForceConstantPotential(unittest.TestCase):
    """
    Unittest class for ForceConstantPotential.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # setup ClusterSpace
        cutoffs = [5.0]
        prim = bulk('Al', 'fcc', a=4.05)
        cs = ClusterSpace(prim, cutoffs)
        parameters = np.random.random((cs.number_of_dofs, ))

        self.prim = prim
        self.cs = cs
        self.parameters = parameters

    def setUp(self):
        """ Create a ForceConstantPotential. """
        self.fcp = ForceConstantPotential(self.cs, self.parameters)

    def test_write_and_read(self):
        """
        Test the write and read functionality.
        """

        # test with file object
        with tempfile.TemporaryFile() as file:
            self.fcp.write(file)
            file.seek(0)
            fcp_read = ForceConstantPotential.read(file)
            self.assertEqual(str(self.fcp), str(fcp_read))

        # test with file name
        with tempfile.NamedTemporaryFile() as file:
            self.fcp.write(file.name)
            fcp_read = ForceConstantPotential.read(file.name)
            self.assertEqual(str(self.fcp), str(fcp_read))

    def test_orbit_data(self):
        """
        Test orbit_data property
        """
        orbit_data = self.fcp.orbit_data
        self.assertEqual(len(orbit_data), len(self.fcp.orbits))
        for orb in orbit_data:
            self.assertIsInstance(orb, dict)

    def test_str(self):
        """
        Test dunder str.
        """
        self.assertIsInstance(str(self.fcp), str)

    def test_repr(self):
        """
        Test dunder repr.
        """
        self.assertIsInstance(repr(self.fcp), str)


if __name__ == '__main__':
    unittest.main()
