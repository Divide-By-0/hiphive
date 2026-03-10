import numpy as np
from ase.build import bulk
from hiphive.cutoffs import Cutoffs, estimate_maximum_cutoff, is_cutoff_allowed

CM = [[6.0, 6.0, 6.0, 5.0, 5.0],
      [0.0, 5.0, 4.0, 3.0, 2.0],
      [0.0, 0.0, 4.0, 3.0, 0.0]]


def test_estimate_maximum_cutoff():
    tol = 1e-3
    atoms = bulk('Al', 'sc', a=1.0, cubic=True).repeat(3)
    maximum_cutoff = 2.0

    estimated = estimate_maximum_cutoff(atoms)
    assert estimated < maximum_cutoff
    assert abs(maximum_cutoff - estimated) < tol

    for c in np.linspace(0.0, maximum_cutoff - tol, 15):
        assert is_cutoff_allowed(atoms, c)
    for c in np.linspace(maximum_cutoff + tol, 4 * maximum_cutoff, 15):
        assert not is_cutoff_allowed(atoms, c)


def test_str_repr():
    cutoffs = Cutoffs(CM)
    assert isinstance(str(cutoffs), str)
    assert isinstance(repr(cutoffs), str)


def test_to_filename_tag():
    cutoffs = Cutoffs(CM)
    tag = cutoffs.to_filename_tag()
    assert isinstance(tag, str)
    assert ' ' not in tag
