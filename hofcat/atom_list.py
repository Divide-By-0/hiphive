class AtomList(list):
    """
    AtomList

    Must support (may change)
    * append(Atom)
    * __contains__(Atom)
    * __len__
    * index(Atom)
    * iter protocoll
    * __getitem__

    Returns Atom structs

    The most critical method is the index method. It can be sped up by e.g.
    sorted containers. However once populated it may not be changed.

    see also
    https://docs.python.org/3/reference/datamodel.html#emulating-container-types

    """
    pass
