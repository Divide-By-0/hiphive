import numbers


class Atom(list):
    """
    Atom struct

    An atom struct object collects the information about the position of an atom
    in site/offset form. I.e. [site, offset_x, offset_y, offset_z]. This is
    relative to some primitive cell object.

    Example::

        atom = Atom(1, 0, 0, 3)
        atom = Atom(1, [0,0,3])

    """
    def __init__(self, *args):
        if len(args) == 2:
            site = args[0]
            offset_x = args[1][0]
            offset_y = args[1][1]
            offset_z = args[1][2]
        elif len(args) == 4:
            site = args[0]
            offset_x = args[1]
            offset_y = args[2]
            offset_z = args[3]
        else:
            raise TypeError

        assert isinstance(site, numbers.Integral), 'site must be integral type'
        assert isinstance(offset_x, numbers.Integral)
        assert isinstance(offset_y, numbers.Integral)
        assert isinstance(offset_z, numbers.Integral)
        super().__init__([site, offset_x, offset_y, offset_z])

    @property
    def site(self):
        return self[0]

    @property
    def offset(self):
        return self[1:]
