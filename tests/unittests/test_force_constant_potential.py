import numpy as np
import tempfile
import pytest

from itertools import product
from ase.build import bulk
from hiphive import ClusterSpace, ForceConstantPotential, ForceConstants


@pytest.fixture(scope='module')
def fcp_components():
    prim = bulk('Ti')
    cs = ClusterSpace(prim, [5.0])
    parameters = np.arange(cs.n_dofs)
    return prim, cs, parameters


@pytest.fixture
def fcp(fcp_components):
    _, cs, parameters = fcp_components
    return ForceConstantPotential(cs, parameters)


def test_write_and_read(fcp):
    with tempfile.NamedTemporaryFile() as f:
        fcp.write(f.name)
        fcp_read = ForceConstantPotential.read(f.name)
    assert str(fcp) == str(fcp_read)
    assert str(fcp.cs_summary) == str(fcp_read.cs_summary)

    with tempfile.TemporaryFile() as f:
        with pytest.raises(ValueError):
            fcp.write(f)

    with tempfile.NamedTemporaryFile() as f:
        fcp.write(f.name)
        with pytest.raises(ValueError):
            ForceConstantPotential.read(f)


def test_old_write_and_read(fcp):
    with tempfile.NamedTemporaryFile() as f:
        fcp._write_old(f.name)
        fcp_read = ForceConstantPotential.read(f.name)
    assert str(fcp) == str(fcp_read)


def test_orbit_data(fcp):
    orbit_data = fcp.orbit_data
    assert len(orbit_data) == len(fcp.orbits)
    for orb in orbit_data:
        assert isinstance(orb, dict)


def test_get_force_constants(fcp, fcp_components):
    prim, cs, parameters = fcp_components
    supercell = prim.repeat(3)
    fcs = fcp.get_force_constants(supercell)
    assert isinstance(fcs, ForceConstants)

    for i, j in product(range(len(supercell)), repeat=2):
        np.testing.assert_almost_equal(fcs[(i, j)], fcs[(j, i)].T)


def test_str(fcp):
    assert isinstance(str(fcp), str)


def test_repr(fcp):
    assert isinstance(repr(fcp), str)


def test_property_metadata(fcp_components):
    _, cs, parameters = fcp_components
    user_metadata = dict(parameters=[1, 2, 3], fit_method='ardr')
    fcp = ForceConstantPotential(cs, parameters, metadata=user_metadata)
    metadata = fcp.metadata

    assert 'parameters' in metadata
    assert 'fit_method' in metadata
    assert 'date_created' in metadata
    assert 'username' in metadata
    assert 'hostname' in metadata
    assert 'hiphive_version' in metadata
