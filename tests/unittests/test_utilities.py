import numpy as np
import pytest

from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from hiphive.utilities import get_displacements, get_neighbor_shells, prepare_structure, \
    find_permutation


@pytest.mark.parametrize('symbol', ['Al', 'Ti', 'Si'])
def test_get_displacements(symbol):
    atoms_ideal = bulk(symbol).repeat(4)
    atoms = atoms_ideal.copy()
    atoms.rattle(1.0)
    ref_disps = atoms.positions - atoms_ideal.positions
    atoms.wrap()
    disps = get_displacements(atoms, atoms_ideal)
    np.testing.assert_almost_equal(ref_disps, disps)


def test_get_displacements_invalid():
    atoms_ideal = bulk('Al').repeat(4)

    atoms = atoms_ideal.copy()
    atoms.numbers[0] = 27
    with pytest.raises(ValueError):
        get_displacements(atoms, atoms_ideal)

    atoms = atoms_ideal.copy()
    atoms.cell = atoms.cell * 1.01
    with pytest.raises(ValueError):
        get_displacements(atoms, atoms_ideal)


def test_get_shells():
    atoms = bulk('Al', a=1.0)
    expected_fcc_dists = [1 / np.sqrt(2), 1.0, np.sqrt(1.5), np.sqrt(2)]
    shells = get_neighbor_shells(atoms, cutoff=1.5)
    assert len(shells) == len(expected_fcc_dists)
    for shell, dist in zip(shells, expected_fcc_dists):
        assert shell.types == ('Al', 'Al')
        assert shell.distance == pytest.approx(dist)
        assert isinstance(str(shell), str)

    atoms = bulk('Al', 'hcp', a=1.0)
    expected_hcp_dists = [1, np.sqrt(2), np.sqrt(8 / 3)]
    shells = get_neighbor_shells(atoms, cutoff=1.65)
    assert len(shells) == len(expected_hcp_dists)
    for shell, dist in zip(shells, expected_hcp_dists):
        assert shell.types == ('Al', 'Al')
        assert shell.distance == pytest.approx(dist)

    atoms = bulk('NaCl', 'rocksalt', a=1.0)
    expected_nacl_shells = [(('Cl', 'Na'), 0.5),
                            (('Cl', 'Cl'), 1 / np.sqrt(2)),
                            (('Na', 'Na'), 1 / np.sqrt(2)),
                            (('Cl', 'Na'), np.sqrt(3) / 2),
                            (('Cl', 'Cl'), 1),
                            (('Na', 'Na'), 1)]
    shells = get_neighbor_shells(atoms, cutoff=1.05)
    assert len(shells) == len(expected_nacl_shells)
    for shell, (types, dist) in zip(shells, expected_nacl_shells):
        assert shell.types == types
        assert shell.distance == pytest.approx(dist)

    dist_tol = 1e-5
    atoms = bulk('Al', a=1.0).repeat(3)
    atoms[0].x += 1.5 * dist_tol
    get_neighbor_shells(atoms, cutoff=1.05, dist_tol=dist_tol)


def test_prepare_structure():
    atoms_ideal = bulk('Al').repeat(4)
    N = len(atoms_ideal)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    forces_ref = np.random.random((N, 3))
    atoms.new_array('forces', forces_ref)
    atoms = prepare_structure(atoms, atoms_ideal)
    assert 'displacements' in atoms.arrays
    np.testing.assert_almost_equal(atoms.arrays['forces'], forces_ref)
    np.testing.assert_almost_equal(atoms.positions, atoms_ideal.positions)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    forces_ref = np.random.random((N, 3))
    atoms.new_array('forces', forces_ref)
    atoms = prepare_structure(atoms, atoms_ideal, check_permutation=False)
    assert 'displacements' in atoms.arrays
    np.testing.assert_almost_equal(atoms.arrays['forces'], forces_ref)
    np.testing.assert_almost_equal(atoms.positions, atoms_ideal.positions)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    forces_ref = np.random.random((N, 3))
    atoms.new_array('forces', forces_ref)
    p = np.arange(0, N, 1)
    np.random.shuffle(p)
    atoms = atoms[p]
    atoms = prepare_structure(atoms, atoms_ideal)
    assert 'displacements' in atoms.arrays
    np.testing.assert_almost_equal(atoms.arrays['forces'], forces_ref)
    np.testing.assert_almost_equal(atoms.positions, atoms_ideal.positions)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    forces_ref = np.random.random((N, 3))
    spc = SinglePointCalculator(atoms, forces=forces_ref)
    atoms.calc = spc
    atoms = prepare_structure(atoms, atoms_ideal)
    assert 'displacements' in atoms.arrays
    np.testing.assert_almost_equal(atoms.arrays['forces'], forces_ref)
    np.testing.assert_almost_equal(atoms.positions, atoms_ideal.positions)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    atoms = prepare_structure(atoms, atoms_ideal, calc=EMT())
    assert 'displacements' in atoms.arrays
    assert 'forces' in atoms.arrays
    np.testing.assert_almost_equal(atoms.positions, atoms_ideal.positions)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    atoms = prepare_structure(atoms, atoms_ideal, calc=EMT(), check_permutation=False)
    assert 'displacements' in atoms.arrays
    assert 'forces' in atoms.arrays
    np.testing.assert_almost_equal(atoms.positions, atoms_ideal.positions)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    forces_ref = np.random.random((N, 3))
    spc = SinglePointCalculator(atoms, forces=forces_ref)
    atoms.calc = spc
    atoms.set_array('forces', forces_ref)
    atoms = prepare_structure(atoms, atoms_ideal)
    assert 'displacements' in atoms.arrays
    np.testing.assert_almost_equal(atoms.arrays['forces'], forces_ref)
    np.testing.assert_almost_equal(atoms.positions, atoms_ideal.positions)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    atoms.calc = EMT()
    forces_ref = atoms.get_forces()
    atoms.calc = None
    atoms.set_array('forces', forces_ref)
    atoms = prepare_structure(atoms, atoms_ideal, calc=EMT())
    assert 'displacements' in atoms.arrays
    np.testing.assert_almost_equal(atoms.arrays['forces'], forces_ref)
    np.testing.assert_almost_equal(atoms.positions, atoms_ideal.positions)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    atoms.calc = EMT()
    atoms.get_forces()
    with pytest.raises(ValueError):
        prepare_structure(atoms, atoms_ideal, calc=EMT())

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    forces_ref = np.random.random((N, 3))
    spc = SinglePointCalculator(atoms, forces=forces_ref)
    atoms.calc = spc
    atoms.set_array('forces', forces_ref + 0.1)
    with pytest.raises(ValueError):
        prepare_structure(atoms, atoms_ideal)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    atoms.calc = EMT()
    forces_ref = atoms.get_forces()
    atoms.calc = None
    atoms.set_array('forces', forces_ref + 0.1)
    with pytest.raises(ValueError):
        prepare_structure(atoms, atoms_ideal, calc=EMT())

    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    with pytest.raises(ValueError):
        prepare_structure(atoms, atoms_ideal)

    alat = 4.0
    atoms_ideal = bulk('Al', a=alat).repeat(4)
    atoms = atoms_ideal.copy()
    inds = np.arange(0, len(atoms_ideal), 1)[::-1]
    atoms = atoms[inds]
    atoms.new_array('forces', np.zeros((len(atoms), 3)))

    atoms2 = prepare_structure(atoms, atoms_ideal)
    assert np.allclose(atoms2.get_array('displacements'), 0)

    atoms2 = prepare_structure(atoms, atoms_ideal, check_permutation=False)
    u = atoms2.get_array('displacements')
    assert np.allclose(u.min(), -alat)
    assert np.allclose(u.max(), alat)


def test_find_permutation():
    atoms_ideal = bulk('NaCl', 'rocksalt', a=5).repeat(2)

    atoms = atoms_ideal.copy()
    atoms.rattle(0.3, seed=42)
    atoms.wrap()
    p = find_permutation(atoms, atoms_ideal)
    assert p == sorted(p)

    atoms = atoms_ideal.copy()
    atoms[0].position = atoms[1].position.copy()
    atoms.rattle(0.3, seed=42)
    with pytest.raises(Exception):
        find_permutation(atoms, atoms_ideal)

    atoms = atoms_ideal.copy()
    atoms.wrap()
    atoms[0].position, atoms[1].position = atoms[1].position.copy(), atoms[0].position.copy()
    atoms.rattle(0.3, seed=42)
    with pytest.raises(Exception):
        find_permutation(atoms, atoms_ideal)
