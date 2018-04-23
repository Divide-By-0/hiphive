"""
The ``utilities`` module contains various support functions and classes.
"""

import numpy as np
from ase.neighborlist import NeighborList

from ..io.logging import Progress
__all__ = ['Progress']


def is_cutoff_allowed(atoms, cutoff):
    """ Checks if atoms is compatible with cutoff

    Parameters
    ----------
    atoms : ASE Atoms object
        structure used for checking compatibility with cutoff
    cutoff : float
        cutoff to be tested

    Returns
    -------
    bool
        True if cutoff compatible with atoms object, else False
    """
    nbrlist = NeighborList(cutoffs=[cutoff / 2] * len(atoms), skin=0,
                           self_interaction=False, bothways=True)
    nbrlist.update(atoms)

    for i in range(len(atoms)):
        neighbors, _ = nbrlist.get_neighbors(i)
        if i in neighbors:
            return False
        if len(neighbors) != len(set(neighbors)):
            return False
    return True


def estimate_maxmium_cutoff(atoms, max_iter=11):
    """ Estimates the maximum possible cutoff given the atoms object

    Parameters
    ----------
    atoms : ASE Atoms object
        structure used for checking compatibility with cutoff
    max_iter : int
        number of iterations in binary search
    """

    # First upper boundary of cutoff
    upper_cutoff = min(np.linalg.norm(atoms.cell, axis=1))

    # generate all possible offsets given upper_cutoff
    nbrlist = NeighborList(cutoffs=[upper_cutoff / 2] * len(atoms), skin=0,
                           self_interaction=False, bothways=True)
    nbrlist.update(atoms)
    all_offsets = []
    for i in range(len(atoms)):
        _, offsets = nbrlist.get_neighbors(i)
        all_offsets.extend([tuple(offset) for offset in offsets])

    # find lower boundary and new upper boundary
    unique_offsets = set(all_offsets)
    unique_offsets.discard((0, 0, 0))
    upper = min(np.linalg.norm(np.dot(offset, atoms.cell))
                for offset in unique_offsets)
    lower = upper / 2.0

    # run binary search between the upper and lower bounds
    for _ in range(max_iter):
        cutoff = (upper + lower) / 2
        if is_cutoff_allowed(atoms, cutoff):
            lower = cutoff
        else:
            upper = cutoff
    return lower


# A general data structure suitable for constant lists which requires
# fast index lookup
class TupleBiMap:
    def __init__(self):
        self._list = list()
        self._dict = dict()

    def __contains__(self, tup):
        assert type(tup) is tuple
        return tup in self._dict

    def __getitem__(self, index):
        return self._list[index]

    def append(self, tup):
        assert type(tup) is tuple
        self._dict[tup] = len(self._list)
        self._list.append(tup)

    def __len__(self):
        return len(self._list)

    def index(self, tup):
        assert type(tup) is tuple
        try:
            return self._dict[tup]
        except KeyError:
            raise ValueError('{} is not in list'.format(tup))

    def copy(self):
        tbm = TupleBiMap()
        tbm._list = self._list.copy()
        tbm._dict = self._dict.copy()
        return tbm
