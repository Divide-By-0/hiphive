class AtomList(list):
    """
    Class for handling list of atoms in a supercell.

    Todo
    ----
    Write and document this class.

    Other parts of the code (e.g., cluster_categorizator) make certain
    assumptions regarding the structure of this class, which are neither
    described nor asserted.


    Must support (may change)

    * append(Atom)
    * __contains__(Atom)
    * __len__
    * index(Atom)
    * iter protocoll
    * __getitem__

    The most critical method is the index method. It can be sped up by e.g.
    sorted containers. However once populated it may not be changed.

    see also
    https://docs.python.org/3/reference/datamodel.html#emulating-container-types

    Returns
    -------
    Atom structs

    """
    pass
