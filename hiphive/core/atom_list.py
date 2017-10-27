from hiphive.core.atoms import Atom


class AtomList:
    '''A collection for handling the atoms in a supercell.'''

    def __init__(self, bi_dir=True):
        self._atom_list = []
        self._bi_dir = bi_dir
        if bi_dir:
            self._atom_dict = {}
        else:
            self._atom_dict = None

    def append(self, *atom):
        '''Append an atom.

        Parameters
        ----------
        atom : HiPhive Atom object
            atom to be added
        '''
        if type(atom[0]) is not Atom:
            atom = Atom(*atom)
        else:
            atom = atom[0]
        site = atom.site
        offset = atom.offset
        representation = [site] + offset
        self._atom_list.append(representation)
        if self._bi_dir is not None:
            self._atom_dict[tuple(representation)] = len(self) - 1

    def __contains__(self, *atom):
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

    def __len__(self):
        return len(self._atom_list)

    def index(self, atom):
        '''Return index of given atom.

        Parameters
        ----------
        atom : HiPhive Atom object
            atom of interest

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
        representation = [site] + offset
        if self._bi_dir:
            try:
                return self._atom_dict[tuple(representation)]
            except KeyError:
                raise ValueError('{} is not in list'.format(representation))
        else:
            return self._atom_list.index(representation)

    def __getitem__(self, index):
        return Atom(self._atom_list[index])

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
        return raw[:,0], raw[:,1:]
