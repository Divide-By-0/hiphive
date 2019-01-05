import itertools


class BaseClusterFilter:
    def __init__(self):
        pass
    def init(self, atoms):
        pass
    def __call__(self, cluster):
        return True

class MaxTripletDistance(BaseClusterFilter):
    def __init__(self, max_dist):
        self._max_dist = max_dist
    def init(self, atoms):
        self._atoms = atoms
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
