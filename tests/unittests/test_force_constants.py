import sys
import tempfile
import numpy as np
import pytest

from io import StringIO
from itertools import product, combinations_with_replacement
from ase.build import bulk
from hiphive import ClusterSpace, ForceConstantPotential, ForceConstants
from hiphive.force_constants import SortedForceConstants, RawForceConstants
from hiphive.force_constants import symbolize_force_constant, \
    array_to_dense_dict, check_label_symmetries, dense_dict_to_sparse_dict


def generate_random_force_constant(cluster, symmetric):
    shape = (3,) * len(cluster)
    if symmetric:
        from hiphive.core.eigentensors import init_ets_from_label_symmetry
        fc = np.zeros(shape)
        for et in init_ets_from_label_symmetry(cluster):
            fc += et * np.random.random()
    else:
        fc = np.random.random(shape)
    return fc


# ---------------------------------------------------------------------------
# Fixtures: SortedForceConstants
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def sorted_fcs_setup():
    supercell = bulk('Al', 'fcc', a=4.0).repeat((2, 2, 1))
    n_atoms = len(supercell)
    pairs = list(combinations_with_replacement(range(n_atoms), r=2))
    triplets = list(combinations_with_replacement(range(n_atoms), r=3))
    fc_dict = {c: generate_random_force_constant(c, True) for c in pairs + triplets}
    return supercell, n_atoms, pairs, triplets, fc_dict


@pytest.fixture
def sorted_fcs(sorted_fcs_setup):
    supercell, n_atoms, pairs, triplets, fc_dict = sorted_fcs_setup
    return SortedForceConstants(fc_dict, supercell)


# ---------------------------------------------------------------------------
# Tests: SortedForceConstants
# ---------------------------------------------------------------------------

def test_sorted_fc_init(sorted_fcs_setup):
    supercell, n_atoms, pairs, triplets, fc_dict = sorted_fcs_setup
    fcs = SortedForceConstants(fc_dict, supercell)
    assert isinstance(fcs, ForceConstants)
    assert isinstance(fcs, SortedForceConstants)

    fc_dict2 = fc_dict.copy()
    fc_dict2[(1, 0)] = np.random.random((3, 3))
    with pytest.raises(ValueError):
        SortedForceConstants(fc_dict2, supercell)

    fc_dict2 = fc_dict.copy()
    fc_dict2[0, n_atoms] = np.random.random((3, 3))
    with pytest.raises(ValueError):
        SortedForceConstants(fc_dict2, supercell)

    fc_dict2 = fc_dict.copy()
    fc_dict2[-1, 0] = np.random.random((3, 3))
    with pytest.raises(ValueError):
        SortedForceConstants(fc_dict2, supercell)

    fc_dict2 = fc_dict.copy()
    fc_dict2[-1, 0] = np.random.random((3, 3))
    sc2 = supercell.copy()
    sc2.pbc = [True, False, True]
    with pytest.raises(ValueError):
        SortedForceConstants(fc_dict2, sc2)


def test_sorted_fc_getitem(sorted_fcs, sorted_fcs_setup):
    _, _, pairs, triplets, fc_dict = sorted_fcs_setup
    for pair in pairs:
        fc_target = fc_dict[pair]
        np.testing.assert_almost_equal(sorted_fcs[pair], fc_target)
        pair2 = tuple(reversed(pair))
        np.testing.assert_almost_equal(sorted_fcs[pair2], fc_target.T)

    for triplet in triplets:
        fc_target = fc_dict[triplet]
        np.testing.assert_almost_equal(sorted_fcs[triplet], fc_target)


def test_sorted_fc_orders_property(sorted_fcs):
    assert sorted_fcs.orders == [2, 3]


def test_sorted_fc_read_write(sorted_fcs):
    with tempfile.NamedTemporaryFile() as f:
        sorted_fcs.write(f.name)
        fcs_read = SortedForceConstants.read(f.name)
    assert sorted_fcs == fcs_read


# ---------------------------------------------------------------------------
# Fixtures: RawForceConstants
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def raw_fcs_setup():
    supercell = bulk('Al', 'fcc', a=4.0).repeat((2, 2, 1))
    n_atoms = len(supercell)
    pairs = list(product(range(n_atoms), repeat=2))
    triplets = list(product(range(n_atoms), repeat=3))
    fc_dict = {}
    for pair in pairs:
        fc_dict[pair] = np.random.random((3, 3))
    for triplet in triplets:
        fc_dict[triplet] = np.random.random((3, 3, 3))
    return supercell, n_atoms, pairs, triplets, fc_dict


@pytest.fixture
def raw_fcs(raw_fcs_setup):
    supercell, n_atoms, pairs, triplets, fc_dict = raw_fcs_setup
    return RawForceConstants(fc_dict, supercell)


# ---------------------------------------------------------------------------
# Tests: RawForceConstants
# ---------------------------------------------------------------------------

def test_raw_fc_init(raw_fcs_setup):
    supercell, n_atoms, pairs, triplets, fc_dict = raw_fcs_setup
    fcs = RawForceConstants(fc_dict, supercell)
    assert isinstance(fcs, ForceConstants)
    assert isinstance(fcs, RawForceConstants)


def test_raw_fc_getitem(raw_fcs, raw_fcs_setup):
    _, _, pairs, triplets, fc_dict = raw_fcs_setup
    for cluster in pairs + triplets:
        np.testing.assert_almost_equal(raw_fcs[cluster], fc_dict[cluster])

    raw_fcs._fc_dict.pop((0, 0))
    np.testing.assert_almost_equal(raw_fcs[(0, 0)], np.zeros((3, 3)))


def test_raw_fc_orders_property(raw_fcs):
    assert raw_fcs.orders == [2, 3]


def test_raw_fc_read_write(raw_fcs):
    with tempfile.NamedTemporaryFile() as f:
        raw_fcs.write(f.name)
        fcs_read = ForceConstants.read(f.name)
    assert raw_fcs == fcs_read


# ---------------------------------------------------------------------------
# Fixtures: ForceConstants
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def fc_potentials():
    prim = bulk('Al', 'fcc')
    supercell = prim.repeat(4)
    cs2 = ClusterSpace(prim, [5.0])
    cs3 = ClusterSpace(prim, [5.0, 4.0])
    fcp2 = ForceConstantPotential(cs2, np.random.random(cs2.n_dofs))
    fcp3 = ForceConstantPotential(cs3, np.random.random(cs3.n_dofs))
    return prim, supercell, fcp2, fcp3


@pytest.fixture
def fcs_pair(fc_potentials):
    prim, supercell, fcp2, fcp3 = fc_potentials
    return fcp2.get_force_constants(supercell), fcp3.get_force_constants(supercell)


# ---------------------------------------------------------------------------
# Tests: ForceConstants
# ---------------------------------------------------------------------------

def test_get_fc_array(fcs_pair, fc_potentials):
    fcs2, fcs3 = fcs_pair
    _, supercell, _, _ = fc_potentials
    n_atoms = len(supercell)

    not_available = set(range(10)) - set(fcs3.orders)
    for order in not_available:
        with pytest.raises(ValueError):
            fcs3.get_fc_array(order=order)

    for order in fcs3.orders:
        fc_array = fcs3.get_fc_array(order=order)
        target_shape = (n_atoms,) * order + (3,) * order
        assert fc_array.shape == target_shape

    fc2 = fcs2.get_fc_array(order=2, format='phonopy')
    assert fc2.shape == (n_atoms, n_atoms, 3, 3)

    fc2 = fcs2.get_fc_array(order=2, format='ase')
    assert fc2.shape == (3 * n_atoms, 3 * n_atoms)

    with pytest.raises(ValueError):
        fcs2.get_fc_array(order=3, format='ase')
    with pytest.raises(ValueError):
        fcs2.get_fc_array(order=2, format='qwerty')


def test_gc_fc_dict(fcs_pair):
    fcs2, fcs3 = fcs_pair
    not_available = set(range(10)) - set(fcs3.orders)
    for order in not_available:
        with pytest.raises(ValueError):
            fcs3.get_fc_dict(order=order)

    for order in fcs3.orders:
        fc_dict = fcs3.get_fc_dict(order=order)
        for cluster in fc_dict:
            assert len(cluster) == order


def test_from_arrays(fc_potentials):
    prim, supercell, fcp2, fcp3 = fc_potentials
    sc3 = prim.repeat(3)
    n_atoms = len(sc3)

    with pytest.raises(ValueError):
        ForceConstants.from_arrays(sc3)

    fc2_bad = np.random.random((n_atoms, n_atoms + 1, 3, 3))
    fc3_bad = np.random.random((n_atoms, n_atoms, n_atoms, 3, 4, 3))
    with pytest.raises(ValueError):
        ForceConstants.from_arrays(sc3, fc2_bad)
    with pytest.raises(ValueError):
        ForceConstants.from_arrays(sc3, fc3_array=fc3_bad)

    fc2_array = np.random.random((n_atoms, n_atoms, 3, 3))
    fc3_array = np.random.random((n_atoms, n_atoms, n_atoms, 3, 3, 3))

    fcs = ForceConstants.from_arrays(sc3, fc2_array, fc3_array)
    assert fcs.orders == [2, 3]

    pairs = [(0, 1), (5, 5), (2, 3), (4, 11)]
    triplets = [(0, 0, 0), (1, 2, 3), (11, 1, 18)]
    for pair in pairs:
        np.testing.assert_almost_equal(fc2_array[pair], fcs[pair])
    for triplet in triplets:
        np.testing.assert_almost_equal(fc3_array[triplet], fcs[triplet])

    fcs = ForceConstants.from_arrays(sc3, fc2_array)
    assert fcs.orders == [2]
    for pair in pairs:
        np.testing.assert_almost_equal(fc2_array[pair], fcs[pair])

    fcs = ForceConstants.from_arrays(sc3, fc3_array=fc3_array)
    assert fcs.orders == [3]
    for triplet in triplets:
        np.testing.assert_almost_equal(fc3_array[triplet], fcs[triplet])

    n_atoms_sc = len(supercell)
    fc2_array = np.zeros((n_atoms_sc, n_atoms_sc, 3, 3))
    for pair in combinations_with_replacement(range(n_atoms_sc), r=2):
        pair2 = tuple(reversed(pair))
        fc2_pair = generate_random_force_constant(pair, True)
        fc2_array[pair] = fc2_pair
        fc2_array[pair2] = fc2_pair.T

    fcs = ForceConstants.from_arrays(supercell, fc2_array)
    assert fcs.orders == [2]
    assert isinstance(fcs, SortedForceConstants)


def test_fc_len(fcs_pair):
    fcs2, fcs3 = fcs_pair
    assert len(fcs2._fc_dict) == len(fcs2)
    assert len(fcs3._fc_dict) == len(fcs3)


def test_fc_add(fc_potentials):
    prim, supercell, fcp2, fcp3 = fc_potentials
    fcs2 = fcp2.get_force_constants(supercell)
    fcs3 = fcp3.get_force_constants(supercell)

    fc3_dict = fcs3.get_fc_dict(order=3)
    fcs3_only = ForceConstants.from_sparse_dict(fc3_dict, supercell)

    fcs23 = fcs2 + fcs3_only
    assert len(fcs23) == len(fcs2) + len(fcs3_only)
    assert fcs23.orders == fcs2.orders + fcs3_only.orders

    for pair in fcs2.clusters:
        np.testing.assert_almost_equal(fcs2[pair], fcs23[pair])
    for triplet in fcs3_only.clusters:
        np.testing.assert_almost_equal(fcs3_only[triplet], fcs23[triplet])

    with pytest.raises(ValueError):
        fcs2 + fc3_dict
    with pytest.raises(ValueError):
        fcs2 + fcs2

    fcs2._supercell.positions[0] += 0.1
    with pytest.raises(ValueError):
        fcs2 + fcs3_only


def test_print_force_constant(fcs_pair):
    fcs2, fcs3 = fcs_pair
    for fcs in [fcs2, fcs3]:
        for cluster in [fcs.clusters[0], fcs.clusters[-1]]:
            captured = StringIO()
            sys.stdout = captured
            try:
                fcs.print_force_constant(cluster)
            finally:
                sys.stdout = sys.__stdout__
            output = captured.getvalue()
            assert f'Cluster: {cluster}' in output
            assert 'Force constant:' in output
            assert np.array_str(fcs[cluster], precision=5, suppress_small=True) in output


def test_fc_eq(fc_potentials):
    prim, supercell, fcp2, fcp3 = fc_potentials
    fcs2 = fcp2.get_force_constants(supercell)
    fcs3 = fcp3.get_force_constants(supercell)

    fcs3_other = fcp3.get_force_constants(supercell)
    assert fcs3 == fcs3_other

    assert not (fcs2 == fcs3)

    fcs3_other._fc_dict[(0, 0)][0, 0] += 0.001
    assert not (fcs3 == fcs3_other)
    fcs3_other._fc_dict[(0, 0)][0, 0] -= 0.001
    assert fcs3 == fcs3_other

    supercell_large = prim.repeat((5, 4, 4))
    fcs2_other = fcp2.get_force_constants(supercell_large)
    assert not (fcs2 == fcs2_other)

    fcs2_other = fcp2.get_force_constants(fcs2.supercell)
    fcs2_other._supercell.positions[2] += 0.1
    assert not (fcs2 == fcs2_other)

    fcs2_other = fcp2.get_force_constants(fcs2.supercell)
    fcs2_other._supercell.cell[1, 1] += 0.01
    assert not (fcs2 == fcs2_other)

    fcs2_other = fcp2.get_force_constants(fcs2.supercell)
    fcs2_other._supercell.numbers[0] = 27
    assert not (fcs2 == fcs2_other)


def test_fc_str_repr(fcs_pair):
    fcs2, fcs3 = fcs_pair
    assert isinstance(str(fcs3), str)
    assert isinstance(repr(fcs3), str)


def test_compute_gamma_frequencies(fcs_pair, fc_potentials):
    fcs2, fcs3 = fcs_pair
    _, supercell, _, _ = fc_potentials
    freqs = fcs3.compute_gamma_frequencies()
    assert len(freqs) == 3 * len(supercell)


def test_assert_acoustic_sum_rules(fcs_pair):
    fcs2, fcs3 = fcs_pair
    fcs2.assert_acoustic_sum_rules()
    fcs3.assert_acoustic_sum_rules()

    fc2_dict = fcs3.get_fc_dict()
    fc2_dict[(0, 0)] += 0.01
    fcs = ForceConstants.from_sparse_dict(fc2_dict, fcs3.supercell)

    with pytest.raises(AssertionError):
        fcs.assert_acoustic_sum_rules()

    fcs.assert_acoustic_sum_rules(order=3)
    fcs.assert_acoustic_sum_rules(order=2, tol=0.1)

    with pytest.raises(ValueError):
        fcs.assert_acoustic_sum_rules(order=4)


def test_read_write_phonopy(fcs_pair):
    fcs2, fcs3 = fcs_pair
    supercell = fcs3.supercell

    with tempfile.NamedTemporaryFile() as fc2_file, \
            tempfile.NamedTemporaryFile() as fc3_file:
        fcs3.write_to_phonopy(fc2_file.name, format='hdf5')
        fcs3.write_to_phono3py(fc3_file.name)
        fc2 = ForceConstants.read_phonopy(supercell, fc2_file.name, format='hdf5')
        fc3 = ForceConstants.read_phono3py(supercell, fc3_file.name)

    fcs_read = fc2 + fc3
    assert fcs3.supercell == fcs_read.supercell
    assert len(fcs3) == len(fcs_read)
    for c in fcs3.clusters:
        np.testing.assert_almost_equal(fcs3[c], fcs_read[c])


def test_read_write_shengBTE(fcs_pair, fc_potentials):
    fcs2, fcs3 = fcs_pair
    prim, supercell, _, _ = fc_potentials

    with tempfile.NamedTemporaryFile() as fc3_file:
        fcs3.write_to_shengBTE(fc3_file.name, prim)
        fcs_read = ForceConstants.read_shengBTE(supercell, fc3_file.name, prim)

    assert fcs3.supercell == fcs_read.supercell
    assert len(fcs3.get_fc_dict(order=3)) == len(fcs_read)
    for c in fcs3.get_fc_dict(order=3):
        np.testing.assert_almost_equal(fcs3[c], fcs_read[c])


# ---------------------------------------------------------------------------
# Fixtures: ForceConstants helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def fc_helpers_fcs():
    supercell = bulk('Al', 'fcc').repeat(4)
    cs2 = ClusterSpace(supercell, [5.0])
    fcp2 = ForceConstantPotential(cs2, np.random.random(cs2.n_dofs))
    return supercell, fcp2.get_force_constants(supercell)


# ---------------------------------------------------------------------------
# Tests: ForceConstants helpers
# ---------------------------------------------------------------------------

def test_array_to_dense_dict():
    n = 10
    fc_array = np.random.random((n, n, n, 3, 3, 3))
    fc_dict = array_to_dense_dict(fc_array)
    for triplet in product(range(n), repeat=3):
        np.testing.assert_almost_equal(fc_array[triplet], fc_dict[triplet])


def test_check_label_symmetries():
    clusters = [(0, 1), (2, 5), (3, 4), (3, 5)]
    fc_dense = {}
    for cluster in clusters:
        fc = np.random.random((3, 3))
        fc_dense[cluster] = fc
        fc_dense[tuple(reversed(cluster))] = fc.T.copy()

    assert check_label_symmetries(fc_dense) is True

    fc_dense[(1, 0)][0, 1] += 0.001
    assert check_label_symmetries(fc_dense) is False


def test_dense_dict_to_sparse_dict():
    clusters = [(0, 1), (2, 5), (3, 4), (3, 5)]
    fc_dense = {}
    for cluster in clusters:
        fc = np.random.random((3, 3))
        fc_dense[cluster] = fc
        fc_dense[tuple(reversed(cluster))] = fc.T.copy()

    fc_sparse = dense_dict_to_sparse_dict(fc_dense)
    assert len(fc_sparse) == len(clusters)
    for c in clusters:
        np.testing.assert_almost_equal(fc_sparse[c], fc_dense[c])


def test_symbolize_force_constants():
    fc2 = np.array([[2.2, 0, 0], [0, 2.2, 0], [0, 0, 2.2]])
    fc2_sym = symbolize_force_constant(fc2)
    for i in range(3):
        assert fc2_sym[i][i] == 'a'
        for j in set(range(3)) - {i}:
            assert fc2_sym[i][j] == 0

    fc2 = np.array([[1, 2, 3], [0, 0, 0], [-1, -2, -3]])
    fc2_sym = symbolize_force_constant(fc2)
    for i in range(3):
        assert fc2_sym[2][i] == '-' + fc2_sym[0][i]
        assert fc2_sym[1][i] == 0
