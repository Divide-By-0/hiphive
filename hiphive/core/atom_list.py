# Contains the AtomList class which is a list container for Atom objects

from .utilities import BiMap
from .atoms import Atom


class AtomList(BiMap):
    pass

"""
class AtomList:
    # TODO: Should inherit some better base class
    '''A collection for storing the atoms in a cell.

    Implements a minimal list interface and supports a bi-directional index
    method implemented with a dict for faster index lookup. This also means
    that atoms can not be deleted from the list.
    '''
    def __init__(self):
        self._bimap = BiMap()

    def append(self, atom):
        '''Append an atom.

        Parameters
        ----------
        atom : hiPhive Atom
            atom to be added
        '''
        tup = self._atom_to_tup(atom)
        self._bimap.append(tup)

    def __contains__(self, atom):
        return self._atom_to_tup(atom) in self._bimap

    def __len__(self):
        return len(self._bimap)

    def index(self, atom):
        '''Return index of given atom.

        Parameters
        ----------
        atom : hiPhive Atom
            atom of interest

        Returns
        -------
        int
            index of given atom
        '''
        tup = self._atom_to_tup(atom)
        try:
            return self._bimap.index(tup)
        except ValueError:
            raise ValueError('{} is not in list'.format(atom))

    def __getitem__(self, index):
        tup = self._bimap[index]
        return Atom(tup[0], tup[1:])

    def copy(self):
        al = AtomList()
        al._bimap = self._bimap.copy()
        return al

    @staticmethod
    def _atom_to_tup(atom):
        return (atom.site, *atom.offset)
"""
