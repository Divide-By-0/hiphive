'''Test for orbit data'''

from hiphive import HiPhive, ForceConstantPotential
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np

tolerance = 1e-6

# dummy reference data
atoms = bulk('Al', cubic=True).repeat(2)
ideal_positions = atoms.positions.copy()
atoms[0].position += [0.1, 0.0, 0.0]
atoms.set_calculator(EMT())
forces = atoms.get_forces()
atoms.new_array('forces', forces)
displacements = atoms.positions - ideal_positions
atoms.new_array('displacements', displacements)
atoms.positions = ideal_positions

# fit job
prim = bulk('Al')
fcp = ForceConstantPotential(prim, [6.0])
hp = HiPhive(fcp)
hp.add_structure(atoms)
# fake parameters to get non-zero FCs
a = hp.get_irreducible_parameters()
a = np.arange(len(a))
hp.set_irreducible_parameters(a)

# testing orbit data
orbits = hp.get_orbit_data()
hp.print_orbit_data()  # increases code coverage ;-)
assert len(orbits) == 5, 'Wrong number of orbits'
print(orbits)
reforbit = {'index': 2,
            'maximum distance': 5.7275649276110334,
            'order': 2,
            'prototype': (0, 2),
            'parameters': [0.0, 0.0, 0.0],
            'size': 2.8637824638055167,
            'parameter indices': [4, 5, 6],
            'eigentensors': [np.array([[0., 0., 0.],
                                       [0., 1., 0.],
                                       [0., 0., 0.]]),
                             np.array([[0.,     0., 0.7071],
                                       [0.,     0., 0.],
                                       [0.7071, 0., 0.]]),
                             np.array([[0.7071, 0., 0.],
                                       [0.,     0., 0.],
                                       [0.,     0., 0.7071]])],
            'geometrical order': 2,
            'fc': np.array([[0., 0., 0.],
                            [0., 0., 0.],
                            [0., 0., 0.]]),
            'number of ofs': 6,
            'prototype index': 2}

for key, value in sorted(orbits[2].items()):
    assert key in reforbit, 'Key ({}) missing in reference orbit'.format(key)
    refvalue = reforbit[key]
    if isinstance(value, int):
        assert value == refvalue, \
            'Value (int) does not match: {}\n {}\n {}'.format(key, value,
                                                              refvalue)
    elif isinstance(value, float):
        assert abs(value - refvalue) < tolerance, \
            'Value (float) does not match: {}\n {}\n {}'.format(key, value,
                                                                refvalue)
    elif isinstance(value, np.ndarray):
        assert np.linalg.norm(value - refvalue) < tolerance, \
            'Value (array) does not match: {}\n {}\n {}'.format(key, value,
                                                                refvalue)
