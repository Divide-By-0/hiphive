'''Test for the restart feature'''

from hiphive import ClusterSpace, StructureContainer
from hiphive.fitting import Optimizer
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np

temporary_file = 'mytmp.pickle'
tolerance = 1e-6

# dummy reference data
atoms = bulk('Al', cubic=True).repeat(3)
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
cs = ClusterSpace(prim, [6.0])
sc = StructureContainer(cs)
sc.add_structure(atoms)
M_orig, f_orig = sc.get_fit_data()

# write to file via filename
try:
    sc.save_to_file(temporary_file)
except Exception:
    assert False, 'Failed to write to file via filename'

# write to file via file object
try:
    f = open(temporary_file, 'wb')
    sc.save_to_file(f)
except Exception:
    assert False, 'Failed to write to file via file object'

# clean up
del sc

# try to restart via filename
try:
    sc = StructureContainer.load_from_file(temporary_file)
except Exception:
    assert False, 'Failed to load from file via filename'

# try to restart via file object
try:
    f = open(temporary_file, 'rb')
    hp = StructureContainer.load_from_file(f)
except Exception:
    assert False, 'Failed to load from file via file object'

# compare data
M_rst, f_rst = hp.get_fit_data()
assert np.all(np.abs(M_rst -
                     M_orig) < tolerance), 'Fit matrices not equal'
assert np.all(np.abs(f_rst -
                     f_orig) < tolerance), 'Target vectors not equal'

try:
    import os
    os.remove(temporary_file)
except Exception:
    pass
