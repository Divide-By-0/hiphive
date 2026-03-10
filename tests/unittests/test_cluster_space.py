import sys
import tempfile
import numpy as np
import pytest

from ase.build import bulk
from hiphive import ClusterSpace
from hiphive.config import Config
from hiphive.cutoffs import Cutoffs, BaseClusterFilter
from io import StringIO

PRIM = bulk('Al', 'fcc', a=4.05)
CUTOFFS = [5.0]


def test_init_with_nonpbc():
    ClusterSpace(PRIM, CUTOFFS)

    prim_tmp = PRIM.copy()
    prim_tmp.pbc = False
    with pytest.raises(ValueError):
        ClusterSpace(prim_tmp, CUTOFFS)

    prim_tmp = PRIM.copy()
    prim_tmp.pbc = [1, 0, 1]
    with pytest.raises(ValueError):
        ClusterSpace(prim_tmp, CUTOFFS)


def test_init_with_short_cutoff():
    atoms = bulk('Al', 'fcc', a=4.0).repeat(2)
    nn_distance = 2.8284271247461903
    cutoff = nn_distance - 1e-2

    cs = ClusterSpace(atoms, [5.0, cutoff])
    assert cs.get_n_dofs_by_order(order=3) == 0

    cs = ClusterSpace(atoms, [cutoff, 5.0])
    assert cs.get_n_dofs_by_order(order=2) == 0

    with pytest.raises(ValueError, match='There are no degrees of freedom'):
        ClusterSpace(atoms, [cutoff])


def test_init_with_with_cluster_filter():
    class MyFilter(BaseClusterFilter):
        def __call__(self, cluster):
            symbols = [self._atoms.get_chemical_symbols()[i] for i in cluster]
            return symbols.count('Na') != 2

    prim = bulk('NaCl', 'rocksalt', a=4.0)
    cs = ClusterSpace(prim, [5.0], cluster_filter=MyFilter())
    for orbit in cs.orbit_data:
        types = tuple(sorted(orbit['prototype_atom_types']))
        assert types != (11, 11)
        assert types in [(11, 17), (17, 17)]


@pytest.mark.parametrize('cutoff', [4.0 - 1e-10, 4.0, 4.0 + 1e-10])
def test_init_pair_cutoff_near_nn_raises(cutoff):
    prim = bulk('Al', 'fcc', a=4.0)
    with pytest.raises(Exception):
        ClusterSpace(prim, [cutoff])


@pytest.mark.parametrize('cutoff', [4.0 - 1e-10, 4.0, 4.0 + 1e-10])
def test_init_triplet_cutoff_near_nn_ok(cutoff):
    prim = bulk('Al', 'fcc', a=4.0)
    ClusterSpace(prim, [5.0, cutoff])


def test_init_with_cutoffs():
    cutoffs_obj = Cutoffs(np.array([[5.0, 5.0, 5.0], [4.0, 4.0, 4.0]]))
    ClusterSpace(PRIM, cutoffs_obj)

    with pytest.raises(TypeError):
        ClusterSpace(PRIM, (5.4, 4.35))


def test_init_with_different_settings():
    ClusterSpace(PRIM, [4.0], sum_rules=True)
    ClusterSpace(PRIM, [5.0, 5.0], acoustic_sum_rules=False)

    conf = Config(acoustic_sum_rules=False)
    ClusterSpace(PRIM, [5.0, 5.0], config=conf)

    conf = Config(acoustic_sum_rules=False)
    with pytest.raises(ValueError):
        ClusterSpace(PRIM, [5.0, 5.0], config=conf, symprec=1e-3)

    with pytest.raises(ValueError):
        ClusterSpace(PRIM, [5.0], rot=True)
    with pytest.raises(TypeError):
        ClusterSpace(PRIM, [5.0], acoustic_sum_rules=[1, 2, 3])


def test_print_tables():
    cs = ClusterSpace(PRIM, [5.0, 5.0])
    captured = StringIO()
    sys.stdout = captured
    try:
        cs.print_tables()
    finally:
        sys.stdout = sys.__stdout__
    output = captured.getvalue()
    assert 'Cutoff Matrix' in output
    assert 'Cluster counts' in output
    assert 'Orbit counts' in output
    assert 'Eigentensor counts' in output


def test_print_orbits():
    cs = ClusterSpace(PRIM, CUTOFFS)
    captured = StringIO()
    sys.stdout = captured
    try:
        cs.print_orbits()
    finally:
        sys.stdout = sys.__stdout__
    output = captured.getvalue()
    assert 'List of Orbits' in output
    assert 'Al Al        |  2.4801  |       (0, 2)' in output


def test_write_and_read():
    cs = ClusterSpace(PRIM, CUTOFFS)

    with tempfile.TemporaryFile() as f:
        cs.write(f)
        f.seek(0)
        cs_read = ClusterSpace.read(f)
    assert str(cs) == str(cs_read)

    with tempfile.NamedTemporaryFile() as f:
        cs.write(f.name)
        cs_read = ClusterSpace.read(f.name)
    assert str(cs) == str(cs_read)
    assert str(cs.summary) == str(cs_read.summary)


def test_get_parameter_indices():
    cs2 = ClusterSpace(PRIM, [5.0])
    cs3 = ClusterSpace(PRIM, [5.0, 4.0])
    cs4 = ClusterSpace(PRIM, [5.0, 4.0, 4.0])

    inds2 = cs4.get_parameter_indices(order=2)
    inds3 = cs4.get_parameter_indices(order=3)
    inds4 = cs4.get_parameter_indices(order=4)

    assert max(inds2) < min(inds3)
    assert max(inds3) < min(inds4)
    assert len(inds2 + inds3 + inds4) == cs4.n_dofs

    assert inds2 == list(range(cs2.n_dofs))
    assert inds2 + inds3 == list(range(cs3.n_dofs))
    assert inds2 + inds3 + inds4 == list(range(cs4.n_dofs))


def test_get_n_dofs_by_order():
    cs2 = ClusterSpace(PRIM, [5.0])
    cs3 = ClusterSpace(PRIM, [5.0, 4.0])
    cs4 = ClusterSpace(PRIM, [5.0, 4.0, 4.0])

    n_dofs2 = cs2.n_dofs
    n_dofs3 = cs3.n_dofs - n_dofs2
    n_dofs4 = cs4.n_dofs - n_dofs3 - n_dofs2

    assert cs4.get_n_dofs_by_order(order=2) == n_dofs2
    assert cs4.get_n_dofs_by_order(order=3) == n_dofs3
    assert cs4.get_n_dofs_by_order(order=4) == n_dofs4


def test_str():
    cs = ClusterSpace(PRIM, [4.0, 2.0])
    assert isinstance(str(cs), str)
