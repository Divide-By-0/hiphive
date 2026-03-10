import numpy as np
import tempfile
import pytest

from ase.build import bulk
from hiphive import ClusterSpace
from hiphive.force_constant_model import ForceConstantModel


@pytest.fixture(scope='module')
def fcm_components():
    prim = bulk('Ti')
    supercell = prim.repeat(4)
    cs = ClusterSpace(prim, [5.0])
    parameters = np.arange(cs.n_dofs)
    return supercell, cs, parameters


@pytest.fixture
def fcm(fcm_components):
    supercell, cs, parameters = fcm_components
    m = ForceConstantModel(supercell, cs)
    m.parameters = parameters
    return m


def test_write_and_read(fcm, fcm_components):
    supercell, cs, parameters = fcm_components

    with tempfile.TemporaryFile() as f:
        fcm.write(f)
        f.seek(0)
        fcm_read = ForceConstantModel.read(f)
    np.testing.assert_almost_equal(fcm.parameters, fcm_read.parameters)
    assert fcm.atoms == fcm_read.atoms

    with tempfile.NamedTemporaryFile() as f:
        fcm.write(f.name)
        fcm_read = ForceConstantModel.read(f.name)
    np.testing.assert_almost_equal(fcm.parameters, fcm_read.parameters)
    assert fcm.atoms == fcm_read.atoms
