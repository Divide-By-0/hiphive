import numpy as np
import tempfile
import pytest

from hiphive.core.orbits import Orbit, OrientationFamily


@pytest.fixture(scope='module')
def orbit_components():
    orientation_families = []
    for i in range(10):
        of = OrientationFamily(i)
        of.cluster_indices = [2 * i, 2 * i + 1]
        of.permutation_indices = [3 * i, 4 * i]
        orientation_families.append(of)

    eigentensors = [np.random.randint(0, 10, (3, 3, 3)) for _ in range(5)]
    eigensymmetries = [tuple(np.random.randint(0, 48, (2,))) for _ in range(3)]

    return {
        'orientation_families': orientation_families,
        'eigentensors': eigentensors,
        'eigensymmetries': eigensymmetries,
        'order': 3,
        'radius': 2.25,
        'max_dist': 3.8,
    }


@pytest.fixture
def orbit(orbit_components):
    o = Orbit()
    o.orientation_families = orbit_components['orientation_families']
    o.eigensymmetries = orbit_components['eigensymmetries']
    o.eigentensors = orbit_components['eigentensors']
    o.order = orbit_components['order']
    o.radius = orbit_components['radius']
    o.maximum_distance = orbit_components['max_dist']
    return o


def test_write_and_read(orbit, orbit_components):
    with tempfile.TemporaryFile() as f:
        orbit.write(f)
        f.seek(0)
        orbit_read = Orbit.read(f)

    for et1, et2 in zip(orbit.eigentensors, orbit_read.eigentensors):
        np.testing.assert_almost_equal(et1, et2)

    for es1, es2 in zip(orbit.eigensymmetries, orbit_read.eigensymmetries):
        assert es1 == es2

    assert orbit.order == orbit_read.order
    assert orbit.radius == orbit_read.radius
    assert orbit.maximum_distance == orbit_read.maximum_distance

    for of1, of2 in zip(orbit.orientation_families, orbit_read.orientation_families):
        assert of1.symmetry_index == of2.symmetry_index
        assert list(of1.cluster_indices) == list(of2.cluster_indices)
        assert list(of1.permutation_indices) == list(of2.permutation_indices)
