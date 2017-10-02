from hiphive.core.atoms import Atom


class AtomList:
    """
    Class for handling list of atoms in a supercell.

    Todo
    ----
    Write and document this class.

    Other parts of the code (e.g., cluster_categorizator) make certain
    assumptions regarding the structure of this class, which are neither
    described nor asserted.

    see also
    https://docs.python.org/3/reference/datamodel.html#emulating-container-types

    Returns
    -------
    Atom structs

    """

    def __init__(self, bi_dir=True):
        self._atom_list = []
        self._bi_dir = bi_dir
        if bi_dir:
            self._atom_dict = {}
        else:
            self._atom_dict = None

    def append(self, *atom):
        if type(atom[0]) is not Atom:
            atom = Atom(*atom)
        else:
            atom = atom[0]
        site = atom.site
        offset = atom.offset
        representation = [site, *offset]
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
        representation = [site, *offset]
        if self._bi_dir:
            return tuple(representation) in self._atom_dict
        else:
            return representation in self._atom_list

    def __len__(self):
        return len(self._atom_list)

    def index(self, atom):
        if type(atom[0]) is not Atom:
            atom = Atom(*atom)
        else:
            atom = atom[0]
        site = atom.site
        offset = atom.offset
        representation = [site, *offset]
        if self._bi_dir:
            try:
                return self._atom_dict[tuple(representation)]
            except KeyError:
                raise ValueError('{} is not in list'.format(representation))
        else:
            return self._atom_list.index(representation)

    def __getitem__(self, index):
        return Atom(self._atom_list[index])
