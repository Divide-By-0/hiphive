"""
The ``utilities`` module contains various support functions and classes.
"""

import numpy as np
from ..io.logging import Progress
__all__ = ['Progress']


# A general data structure suitable for constant lists which requires
# fast index lookup
class TupleBiMap:
    def __init__(self):
        self._list = list()
        self._dict = dict()

    def __contains__(self, tup):
        assert type(tup) is tuple
        return tup in self._dict

    def __getitem__(self, index):
        return self._list[index]

    def append(self, tup):
        assert type(tup) is tuple
        self._dict[tup] = len(self._list)
        self._list.append(tup)

    def __len__(self):
        return len(self._list)

    def index(self, tup):
        assert type(tup) is tuple
        try:
            return self._dict[tup]
        except KeyError:
            raise ValueError('{} is not in list'.format(tup))

    def copy(self):
        tbm = TupleBiMap()
        tbm._list = self._list.copy()
        tbm._dict = self._dict.copy()
        return tbm
