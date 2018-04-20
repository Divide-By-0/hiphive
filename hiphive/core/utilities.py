"""
The ``utilities`` module contains various support functions and classes.
"""


import pickle
import numpy as np
from ase.neighborlist import NeighborList


# TODO: Remove this
from ..io.logging import Progress
__all__ = ['Progress']


# TODO: Finish this class
class Cutoffs(dict):
    """This is the start of a container to hold information related to cutoffs.

    Right now it only checks that the lower-order cutoffs are larger than
    the higher-order cutoffs.

    Parameters
    ----------
    cutoffs : list of floats
        list of cutoffs by order
    """
    def __init__(self, cutoffs):
        for i in range(len(cutoffs) - 1):
            assert cutoffs[i] >= cutoffs[i + 1]
        _cutoffs = {order + 2: cutoff for order, cutoff in
                    enumerate(cutoffs)}
        self.update(_cutoffs)

    def write(self, fileobj):
        cutoffs = []
        for key in sorted(self):
            cutoffs.append(self[key])
        data = {'cutoffs': cutoffs}
        pickle.dump(data, fileobj)

    def read(fileobj):
        data = pickle.load(fileobj)
        return Cutoffs(data['cutoffs'])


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
