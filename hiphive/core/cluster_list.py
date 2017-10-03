import numbers


class ClusterList:
    '''
    ClusterList

    Should support fast indexing. Code depends on indices not being changed.

    Todo
    ----
    Other parts of the code (e.g., cluster_categorizator) make certain
    assumptions regarding the structure of this list, which are neither
    described nor asserted.
    '''

    def __init__(self, bi_dir=True):
        self._cluster_list = []
        self._bi_dir = bi_dir
        if bi_dir:
            self._cluster_dict = {}
        else:
            self._cluster_dict = None

    def append(self, cluster):
        for i in cluster:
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
        return self._cluster_list[index]
