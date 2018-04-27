"""
The ``utilities`` module contains various support functions and classes.
"""

from ..io.logging import Progress
__all__ = ['Progress']


# A general data structure suitable for constant lists which requires
# fast index lookup
class BiMap:
    def __init__(self):
        self._list = list()
        self._dict = dict()

    def __contains__(self, v):
        return v in self._dict

    def __getitem__(self, index):
        return self._list[index]

    def append(self, v):
        self._dict[v] = len(self._list)
        self._list.append(v)

    def __len__(self):
        return len(self._list)

    def index(self, v):
        try:
            return self._dict[v]
        except KeyError:
            print(self._dict)
            raise ValueError('{} is not in list'.format(v))

    def copy(self):
        tbm = BiMap()
        tbm._list = self._list.copy()
        tbm._dict = self._dict.copy()
        return tbm
