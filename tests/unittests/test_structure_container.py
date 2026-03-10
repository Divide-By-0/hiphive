import io
import numpy as np
import tarfile
import tempfile
import pytest

from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.calculators.emt import EMT
from hiphive import ClusterSpace, StructureContainer
from hiphive.force_constant_model import ForceConstantModel
from hiphive.structure_container import FitStructure, are_configurations_equal


@pytest.fixture(scope='module')
def sc_shared():
    prim = bulk('Al', 'fcc', a=4.05)
    cs = ClusterSpace(prim, [5.0])
    supercell = prim.repeat(4)
    rand_fit_matrix = np.random.random((len(supercell) * 3, cs.n_dofs))

    calc = EMT()
    rattled_structures = []
    for i in range(7):
        atoms = supercell.copy()
        atoms.calc = calc
        atoms.rattle(0.05, seed=i)
        forces = atoms.get_forces()
        displacements = atoms.positions - supercell.positions
        atoms.positions = supercell.get_positions()
        atoms.calc = None
        atoms.new_array('displacements', displacements)
        atoms.new_array('forces', forces)
        rattled_structures.append(atoms)

    return cs, supercell, rand_fit_matrix, rattled_structures


@pytest.fixture
def sc(sc_shared):
    cs, *_ = sc_shared
    return StructureContainer(cs)


def test_init(sc_shared):
    cs, supercell, rand_fit_matrix, rattled_structures = sc_shared
    assert isinstance(StructureContainer(cs), StructureContainer)

    M = rand_fit_matrix
    fs_list = [FitStructure(atoms, M) for atoms in rattled_structures]
    assert isinstance(StructureContainer(cs, fs_list), StructureContainer)


def test_len(sc, sc_shared):
    _, _, _, rattled_structures = sc_shared
    for structure in rattled_structures:
        sc.add_structure(structure)
        assert len(sc) == len(sc._structure_list)


def test_getitem(sc, sc_shared):
    _, _, _, rattled_structures = sc_shared
    for structure in rattled_structures:
        sc.add_structure(structure)
    for i, structure in enumerate(rattled_structures):
        assert sc[i].atoms == structure


def test_data_shape(sc, sc_shared):
    cs, _, _, rattled_structures = sc_shared
    structure = rattled_structures[0]
    assert sc.data_shape is None
    sc.add_structure(structure)
    assert sc.data_shape == (3 * len(structure), cs.n_dofs)


def test_cluster_space(sc, sc_shared):
    cs, *_ = sc_shared
    assert str(sc.cluster_space) == str(cs)


@pytest.mark.parametrize('content', [
    b'',                          # empty file
    b'not a tar file at all',     # garbage data
    None,                         # truncated: first 32 bytes of a valid tar
])
def test_read_corrupt_file(sc, sc_shared, content):
    """Reading a truncated or corrupt file must raise an exception, not silently succeed."""
    if content is None:
        # Build a valid tar then truncate it
        buf = io.BytesIO()
        sc.write(buf)
        content = buf.getvalue()[:32]

    f = io.BytesIO(content)
    with pytest.raises((tarfile.ReadError, EOFError, Exception)):
        StructureContainer.read(f)


def test_write_and_read(sc, sc_shared):
    cs, _, _, rattled_structures = sc_shared

    with tempfile.TemporaryFile() as f:
        sc.write(f)
        f.seek(0)
        sc_read = StructureContainer.read(f)
    assert str(sc._cs) == str(sc_read._cs)
    assert sc_read._previous_fcm is None

    for structure in rattled_structures:
        sc.add_structure(structure)

    with tempfile.TemporaryFile() as f:
        sc.write(f)
        f.seek(0)
        sc_read = StructureContainer.read(f)
    assert isinstance(sc_read._previous_fcm, ForceConstantModel)
    assert str(sc_read) == str(sc)

    M, fv = sc.get_fit_data()
    M_read, fv_read = sc_read.get_fit_data()
    np.testing.assert_almost_equal(M, M_read)
    np.testing.assert_almost_equal(fv, fv_read)

    with tempfile.TemporaryFile() as f:
        sc.write(f)
        f.seek(0)
        sc_read = StructureContainer.read(f, read_structures=False)
    assert str(sc._cs) == str(sc_read._cs)
    assert sc_read.data_shape is None


def test_add_structure(sc, sc_shared):
    _, _, _, rattled_structures = sc_shared

    structure = rattled_structures[0].copy()
    structure.set_array('displacements', None)
    with pytest.raises(ValueError, match='Atoms must have displacements array'):
        sc.add_structure(structure)

    structure = rattled_structures[0].copy()
    structure.set_array('forces', None)
    with pytest.raises(ValueError, match='Atoms must have forces'):
        sc.add_structure(structure)

    structure = rattled_structures[0].copy()
    forces = structure.get_array('forces')
    structure.set_array('forces', None)
    calc = SinglePointCalculator(structure, forces=forces)
    structure.calc = calc
    sc.add_structure(structure)
    assert len(sc._structure_list) == 1

    structure = rattled_structures[0].copy()
    with pytest.raises(ValueError, match='Atoms is identical to structure'):
        sc.add_structure(structure)

    sc.delete_all_structures()
    for i, structure in enumerate(rattled_structures):
        sc.add_structure(structure, E_pot=i)
    assert [fs.E_pot for fs in sc].count(0) == 1


def test_delete_all_structures(sc, sc_shared):
    _, _, _, rattled_structures = sc_shared
    for structure in rattled_structures:
        sc.add_structure(structure)
    assert len(sc) == len(rattled_structures)
    sc.delete_all_structures()
    assert len(sc) == 0


def test_get_fit_data(sc, sc_shared):
    _, _, _, rattled_structures = sc_shared
    assert sc.get_fit_data() is None

    for structure in rattled_structures:
        sc.add_structure(structure)

    partial_indices = [0, 3]
    target_n_rows = 3 * len(structure) * len(partial_indices)
    M_partial, f_partial = sc.get_fit_data(partial_indices)
    assert M_partial.shape[0] == target_n_rows
    assert f_partial.shape[0] == target_n_rows

    target_n_rows = 3 * len(structure) * len(rattled_structures)
    M_full, f_full = sc.get_fit_data()
    assert M_full.shape[0] == target_n_rows
    assert f_full.shape[0] == target_n_rows


def test_sc_str(sc):
    assert isinstance(str(sc), str)


def test_sc_repr(sc):
    assert isinstance(repr(sc), str)


def test_are_configurations_equal():
    atoms1 = bulk('Al', 'fcc', a=4.05).repeat((3, 2, 1))
    atoms1.new_array('forces', np.random.random((len(atoms1), 3)))
    atoms2 = atoms1.copy()

    assert are_configurations_equal(atoms1, atoms2)

    atoms2_copy = atoms2.copy()
    atoms2_copy.pbc = [False, True, True]
    assert not are_configurations_equal(atoms1, atoms2_copy)

    atoms2_copy = atoms2.copy()
    atoms2_copy.cell[1][2] += 0.1
    assert not are_configurations_equal(atoms1, atoms2_copy)

    atoms2_copy = atoms2.copy()
    atoms2_copy.new_array('arr', np.random.random((len(atoms2_copy), 3)))
    assert not are_configurations_equal(atoms1, atoms2_copy)

    atoms2_copy = atoms2.copy()
    atoms2_copy.set_array('forces', None)
    atoms2_copy.new_array('arr', np.random.random((len(atoms2_copy), 3)))
    assert not are_configurations_equal(atoms1, atoms2_copy)


# ---------------------------------------------------------------------------
# FitStructure tests
# ---------------------------------------------------------------------------

@pytest.fixture
def fit_structure():
    atoms = bulk('Al', 'fcc', a=4.05).repeat((3, 2, 1))
    atoms.set_array('displacements', np.random.random((len(atoms), 3)))
    atoms.set_array('forces', np.random.random((len(atoms), 3)))
    fit_matrix = np.random.random((len(atoms) * 3, 50))
    return FitStructure(atoms, fit_matrix, tag='123')


def test_fit_structure_str(fit_structure):
    assert isinstance(str(fit_structure), str)


def test_fit_structure_repr(fit_structure):
    assert isinstance(repr(fit_structure), str)


def test_fit_structure_getattr():
    atoms = bulk('Al', 'fcc', a=4.05).repeat((3, 2, 1))
    atoms.set_array('displacements', np.random.random((len(atoms), 3)))
    atoms.set_array('forces', np.random.random((len(atoms), 3)))
    fit_matrix = np.random.random((len(atoms) * 3, 50))
    meta_data = dict(E_pot=2.123, dft_code='vasp', c=[0.5, 0.5])
    fs = FitStructure(atoms, fit_matrix, **meta_data)

    for key, val in meta_data.items():
        assert fs.__getattr__(key) == val

    assert fs.E_pot == meta_data['E_pot']
    assert fs.dft_code == meta_data['dft_code']
    assert fs.c == meta_data['c']

    fs._atoms
    with pytest.raises(AttributeError):
        fs.hello_world
