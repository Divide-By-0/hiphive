"""
Tests shengBTE write force constants
"""
import numpy as np
from ase.build import bulk
from hiphive import ClusterSpace, ForceConstantPotential
from hiphive.io.shengBTE import write_shengBTE_fc3


prim = bulk('Al', a=4.05, cubic=True)
supercell = prim.repeat(5)

cs = ClusterSpace(prim, [6.0, 6.0])
params = np.random.random(cs.n_dofs)
fcp = ForceConstantPotential(cs, params)
fcs = fcp.get_force_constants(supercell)

write_shengBTE_fc3('test_fc3', fcs, prim)
