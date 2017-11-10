'''Test for orbit data'''

import numpy as np
from ase.build import bulk
from hiphive import ClusterSpace
from hiphive import ForceConstantPotential
import os

tolerance = 1e-6

# fit job
prim = bulk('Al')
cs = ClusterSpace(prim, [6.0])
parameters = list(range(cs.number_of_degrees_of_freedom))
fcp = ForceConstantPotential(cs, parameters)
fcp.print_summary()  # increases code coverage ;-)

# testing orbit data
orbits = fcp.get_orbit_data()
# line use to generate the original reference data
# np.save('orbit_data.ref', orbits)

if 'test_dir' not in locals():
    test_dir = os.path.dirname(os.path.realpath(__file__))
try:
    reference_orbits = np.load(test_dir + '/orbit_data.ref')
except FileNotFoundError:
    assert False, 'Failed to load file with reference data'

assert len(orbits) == len(reference_orbits), 'Wrong number of orbits'

for orbit, reforbit in zip(orbits, reference_orbits):

    for key, value in orbit.items():
        assert key in reforbit, \
            'Key ({}) missing in reference orbit'.format(key)

        refvalue = reforbit[key]
        if isinstance(value, int):
            assert value == refvalue, \
                'Value (int) does not match: {}\n {}\n {}'.format(key,
                                                                  value,
                                                                  refvalue)
        elif isinstance(value, float):
            assert abs(value - refvalue) < tolerance, \
                'Value (float) does not match: {}\n {}\n {}'.format(key,
                                                                    value,
                                                                    refvalue)
        elif isinstance(value, np.ndarray):
            assert np.linalg.norm(value - refvalue) < tolerance, \
                'Value (array) does not match: {}\n {}\n {}'.format(key,
                                                                    value,
                                                                    refvalue)
