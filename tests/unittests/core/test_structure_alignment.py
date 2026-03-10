import pytest
from ase.build import bulk
from hiphive.core.structure_alignment import _assert_structures_match


def test_assert_structures_match():
    atoms = bulk('Al').repeat(3)

    # different num atoms
    atoms2 = atoms.copy()
    atoms2.append(atoms2[0])
    with pytest.raises(ValueError):
        _assert_structures_match(atoms, atoms2)

    # different symbols
    atoms2 = atoms.copy()
    atoms2.numbers[0:4] = 27
    with pytest.raises(ValueError):
        _assert_structures_match(atoms, atoms2)

    # different cell
    atoms2 = atoms.copy()
    atoms2.set_cell(atoms2.cell * 1.01)
    with pytest.raises(ValueError):
        _assert_structures_match(atoms, atoms2)
