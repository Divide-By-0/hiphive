#TODO: Missing module docstring
from hiphive.core.atoms import Atom
import numpy as np


class AtomList:
    # TODO: Should inherit some better base class
    '''A collection for storing the atoms in a cell.

    Implements a minimal list interface and supports a bi-directional index
    method implemented with a dict for a bit faster index lookup. This also
    means that atoms can not be deleted from the list.

    Parameters
    ----------
    bi_dir : bool, optional
        If True the Atom list will contain and use a dictionary for lookup for
        fast index and contains methods
    '''
    # TODO: When would we not want the bi-dir functionality?
    def __init__(self, bi_dir=True):
        self._atom_list = []
        self._bi_dir = bi_dir
        if bi_dir:
            self._atom_dict = {}
        else:
            self._atom_dict = None

    # TODO: Explicit is bettet than implicit. Use kws?
    def append(self, *atom):
        '''Append an atom.

        Examples
        --------

        >>> atom = Atom(1,[2,3,4])
        >>> atom_list.append(atom)
        >>> atom_list.append(1,[2,3,4])
        >>> atom_list.append([1,2,3,4])
        >>> atom_list.append(1,2,3,4)

        Parameters
        ----------
        atom : representation of an atom
            atom to be added, see examples
        '''
        # TODO: This check is everywhere. refactor
        if type(atom[0]) is not Atom:
            atom = Atom(*atom)
        else:
            atom = atom[0]
        site = atom.site
        offset = atom.offset
        representation = [site] + list(offset)
        self._atom_list.append(representation)
        if self._bi_dir is not None:
            self._atom_dict[tuple(representation)] = len(self) - 1

    def __contains__(self, *atom):
        '''Return atom in self.

        See append for format of atom
        '''
        if type(atom[0]) is not Atom:
            atom = Atom(*atom)
        else:
            atom = atom[0]
        site = atom.site
        offset = atom.offset
        representation = [site] + offset
        if self._bi_dir:
            return tuple(representation) in self._atom_dict
        else:
            return representation in self._atom_list

    # TODO: Missing docstring
    def __len__(self):
        return len(self._atom_list)

    def index(self, atom):
        '''Return index of given atom.

        Parameters
        ----------
        atom : atom representation
            atom of interest, see append for format

        Returns
        -------
        int
            index of given atom
        '''
        if type(atom[0]) is not Atom:
            atom = Atom(*atom)
        else:
            atom = atom[0]
        site = atom.site
        offset = atom.offset
        representation = [site] + list(offset)
        if self._bi_dir:
            try:
                return self._atom_dict[tuple(representation)]
            except KeyError:
                raise ValueError('{} is not in list'.format(representation))
        else:
            return self._atom_list.index(representation)

    # TODO: docstring
    def __getitem__(self, index):
        return Atom(self._atom_list[index])

    # TODO: Is this a 1% use-case?
    def get_raw_data(self):
        '''Returns a copy of the raw data stored internally.

        Does not return the mapping from atom to index (the bi direction)

        Returns
        -------
        site_numbers : ndarray
            The site numbers of the atoms
        offsets : ndarray
            An N by 3 ndarray with the offsets of the atoms
        '''
        raw = np.array(self._atom_list)
        return raw[:, 0], raw[:, 1:]

    # TODO: Use deepcopy?
    def copy(self):
        al = AtomList()
        al._atom_list = self._atom_list.copy()
        if self._bi_dir:
            al._atom_dict = self._atom_dict.copy()
            al._bi_dir = True
        return al
