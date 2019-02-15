.. _cutoffs_and_cluster_filters:
.. highlight:: python
.. index::
   single: Cutoffs and cluster filters


Cutoffs and cluster filters
===========================

In this tutorial the cutoffs and cluster filter in hiphive will be discussed.

Cutoffs
-------
A cluster of lattice sites (i, j, k, ...) is defined to be inside a cutoff if **all**
pairwise interatomic distances in the cluster is less than the cutoff.

Cutoffs in hiphive can be set for each expansion order as well as for each n-body interaction.
This can be seen as a matrix of cutoffs, i.e.

  +------------+-----+-----+-----+-----+-----+
  | body/order |  2  |  3  |  4  |  5  |  6  |
  +------------+-----+-----+-----+-----+-----+
  |      2     | 6.0 | 6.0 | 6.0 | 5.0 | 5.0 |
  +------------+-----+-----+-----+-----+-----+
  |      3     |  -  | 5.0 | 5.0 | 5.0 | 4.0 |
  +------------+-----+-----+-----+-----+-----+
  |      4     |  -  |  -  | 4.0 | 4.0 | 3.5 |
  +------------+-----+-----+-----+-----+-----+


The order of a cluster (i.j, k, ...) is given by the number of lattice sites in the cluster,
whereas the body (n-body interaction) is given by the number of unique lattice sites in the cluster.


Cluster filters
---------------
Hiphive also allows users to use custom cluster filters. These can be used to further filter
the clusters that are inside the given cutoffs. The cluster filter has one main function which is
to given a cluster (i, j, k, ...) return True or False depending if the cluster should be kept or not.
The ``BaseClusterFilter`` code looks like this::

    class BaseClusterFilter:
        def __init__(self):
            pass

        def setup(self, atoms):
            """ The filter is passed the environment of the primitive cell """
            self._atoms = atoms

        def __call__(self, cluster):
            """ Return True or False when a cluster is proposed """
            return True

Where the setup functions can be used to pre-define or pre-calculate things in
order to make the filter function work. Filtering can thus be based on both geometrical aspects,
such as if this cluster contains atoms close to a defect then include it otherwise discard it.
It can also be based on the atomic species, for example the following filter will
only consider higher order clusters if they contain atleast one oxygen atom.::

    class MyOxygenFilter(BaseClusterFilter):

        def __call__(self, cluster):
            """ Return True or False when a cluster is proposed """
            order = len(cluster)
            if order == 2:
                return True
            else:
                if any(self._atoms[i].symbol == 'O' for i in cluster):
                    return True
                else:
                    return False

    cf = MyOxygenFilter()
    cs = ClusterSpace(prim, [6.0, 6.0, 6.0], cluster_filter=cf)


A common filter to use is the ``MaxTripletDistance`` which enforces that at most one pair
distance in a 3-body cluster is above a certain cutoff. This is similar to the cutoff used in
interatomic potentials such as Tersoff.

In the examples/cluster_filters/ we also provide an example on how to generate a
higher order model for atoms on the surface whereas the other atoms are only treated
harmonically.


Please note that the cutoffs from the ``Cutoffs`` object is always enforced and then afterwards
the cluster filter is applied. Meaning clusters that are outside the cutoffs but would've been accepted by
the cluster filters will not be inlcuded in the ClusterSpace.


Source code
-----------

.. |br| raw:: html

   <br />

.. container:: toggle

    .. container:: header

       Usage of max triplet distance filter |br|
       ``examples/cluster_filters/max_triplet_distance.py``

    .. literalinclude:: ../../../examples/cluster_filters/max_triplet_distance.py

.. container:: toggle

    .. container:: header

       Usage of max triplet distance filter |br|
       ``examples/cluster_filters/surface_filter.py``

    .. literalinclude:: ../../../examples/cluster_filters/surface_filter.py
