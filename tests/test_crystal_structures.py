"""
Tests building FCP FCM and fitjob for a few different crystal structures.
"""
import numpy as np
from ase.build import bulk
from hiphive import ForceConstantPotential, ForceConstantModel, FitJob


def generate_supercell(prim, repeat=(4, 4, 5)):
    """ Generates supercell given a primitive object """
    supercell = prim.repeat(repeat)

    displacements = np.random.random((supercell.positions.shape))
    forces = np.random.random((supercell.positions.shape))
    supercell.new_array('displacements', displacements)
    supercell.new_array('forces', forces)

    # rotate supercell
    supercell.rotate(180 * np.random.random(), v=(1, 2, 3), rotate_cell=True)
    return supercell


a0 = 3.0
cutoffs = [3.5]

# structure lists
monoatomic_structures = ['sc', 'bcc', 'fcc', 'hcp', 'diamond']
binary_structures = ['rocksalt', 'zincblende', 'cesiumchloride', 'wurtzite']


# generate structures
crystal_structures = {}
for crystal in monoatomic_structures:
    prim = bulk('Ta', crystal, a=a0)
    supercell = generate_supercell(prim)
    crystal_structures[crystal] = (prim, supercell)

for crystal in binary_structures:
    prim = bulk('NaCl', crystal, a=a0)
    supercell = generate_supercell(prim)
    crystal_structures[crystal] = (prim, supercell)


# test all structures
for crystal, (prim, supercell) in crystal_structures.items():
    try:
        fcp = ForceConstantPotential(prim, cutoffs)
    except Exception as e:
        assert False, 'Failed to build FCP for %s : %s' % (crystal, e)
        break

    try:
        fcm = ForceConstantModel(supercell, fcp)
    except Exception as e:
        assert False, 'Failed to build FCM for %s : %s' % (crystal, e)
        break

    try:
        fitjob = FitJob(fcp, [supercell])
        fitjob.update_fit_data()
    except Exception as e:
        assert False, 'Failed to build fitjob for %s : %s' % (crystal, e)
        break
