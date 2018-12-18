"""
Tests shengBTE write force constants
"""
import numpy as np
from tempfile import NamedTemporaryFile
from ase.build import bulk
from hiphive import ClusterSpace, ForceConstantPotential
from hiphive.io.shengBTE import write_shengBTE_fc3, read_shengBTE_fc3,\
                                _fcs_to_shengBTE_data


prim = bulk('Al', a=4.05)
supercell = prim.repeat(5)

cs = ClusterSpace(prim, [6.0, 6.0])
params = np.random.random(cs.n_dofs)
fcp = ForceConstantPotential(cs, params)
fcs = fcp.get_force_constants(supercell)

with NamedTemporaryFile('w') as f:

    # write
    write_shengBTE_fc3(f.name, fcs, prim)

    # read
    read_data = read_shengBTE_fc3(f.name)

    # compare
    target_data = _fcs_to_shengBTE_data(fcs, prim)
    for row, row2 in zip(read_data, target_data):
        i, j, k, cell_pos2, cell_pos3, fc3_ijk = row
        i2, j2, k2, cell_pos22, cell_pos32, fc3_ijk2 = row2

        assert (i, j, k) == (i2, j2, k2)
        assert np.allclose(cell_pos2, cell_pos22)
        assert np.allclose(cell_pos3, cell_pos32)
        assert np.allclose(fc3_ijk, fc3_ijk2)
