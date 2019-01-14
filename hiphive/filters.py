class BaseClusterFilter:
    """ The base cluster filter used in hiphive

    This filter simply accepts all proposed clusters

    A correct subclass should implement the same methods
    """
    def __init__(self):
        """ Init the filter with some parameters """
        pass

    def init(self, atoms):
        """ The filter knows the environment of the primitive cell
        Parameters
        ----------
        atoms : ase.Atoms
            Non-pbc primitive cell plus neighboring atoms
        """
        self._atoms = atoms
        pass

    def __call__(self, cluster):
        """ Return True or False when a cluster is proposed

        Parameters
        ----------
        cluster : tuple(int)
            the indices of the proposed cluster refering to the internal atoms
            object
        """
        return True


class MaxTripletDistance(BaseClusterFilter):
    def __init__(self, max_dist):
        """ Rejects large three-body clusters

        If two or all pairs within the cluster is further away from each other
        than the specified distance the cluster is rejected. Alternatively,
        only one pair distance can be more than the specified cutoff

        The filter only rejects for three-body clusters. All other are
        accepted.

        Parameters
        ----------
        max_dist : float
            The maximum distance allowed for the two closest pairs
        """
        self._max_dist = max_dist

    def __call__(self, cluster):
        cluster = tuple(set(cluster))
        if len(cluster) != 3:
            return True
        i, j, k = cluster
        ij = self._atoms.get_distance(i, j) < self._max_dist
        ik = self._atoms.get_distance(i, k) < self._max_dist
        jk = self._atoms.get_distance(j, k) < self._max_dist

        if (ij and (ik or jk)) or (ik and jk):
            return True
        return False
