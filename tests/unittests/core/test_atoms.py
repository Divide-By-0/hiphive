import pytest
from hiphive.core.atoms import Atom


@pytest.fixture
def atom():
    return Atom(5, (1, 3, 4))


def test_site(atom):
    assert atom.site == 5


def test_offset(atom):
    assert atom.offset == (1, 3, 4)
