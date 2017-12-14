"""Contains the cluster list class which is a list like container for clusters
"""
import numbers


class ClusterList:
    # TODO: Should inherit some base class
    # TODO: Fix what happens with duplicate clusters etc.
    # TODO: sane check inputs
    '''A collection for handling a set of clusters.

    See the AtomList for details since the functionality is the basically the
    same
    '''

    def __init__(self, bi_dir=True):
        self._cluster_list = []
        self._bi_dir = bi_dir
        if bi_dir:
            self._cluster_dict = {}
        else:
            self._cluster_dict = None

    def append(self, cluster):
        '''Append a cluster.

        Parameters
        ----------
        cluster : list of ints
            cluster to be added
        '''
        for i in cluster:  # TODO: partition
            assert isinstance(i, numbers.Integral)
        cluster = tuple(cluster)
        self._cluster_list.append(cluster)
        if self._bi_dir is not None:
            self._cluster_dict[cluster] = len(self) - 1

    def __contains__(self, cluster):
        for i in cluster:
            assert isinstance(i, numbers.Integral)
        cluster = tuple(cluster)
        if self._bi_dir:
            return cluster in self._cluster_dict
        else:
            return cluster in self._cluster_list

    def __len__(self):
        return len(self._cluster_list)

    def index(self, cluster):
        '''Return index of given cluster.

        Parameters
        ----------
        cluster : list of ints
            cluster of interest

        Returns
        -------
        int
            index of given cluster
        '''
        for i in cluster:
            assert isinstance(i, numbers.Integral)
        cluster = tuple(cluster)
        if self._bi_dir:
            try:
                return self._cluster_dict[cluster]
            except KeyError:
                raise ValueError('{} is not in list'.format(cluster))
        else:
            return self._cluster_list.index(cluster)

    def __getitem__(self, index):
        # TODO: assert input
        return self._cluster_list[index]

    def copy(self):  # TODO: Use deepcopy
        cl = ClusterList()
        cl._cluster_list = self._cluster_list.copy()
        if self._bi_dir:
            cl._cluster_dict = self._cluster_dict.copy()
        return cl
