class ClusterList(list):
    '''
    ClusterList

    Should support fast indexing. Code depends on indices not being changed.

    Todo
    ----
    Other parts of the code (e.g., cluster_categorizator) make certain
    assumptions regarding the structure of this list, which are neither
    described nor asserted.
    '''

    def append(self, iterable):
        super().append(list(iterable))
