"""
The ``utilities`` module contains various support functions and classes.
"""
from collections import defaultdict
from ..io.logging import Progress
from sympy.core import S
import sympy
__all__ = ['Progress']

def fma(d1, m, d2):
    keys_to_delete = []
    for k, v in d2.items():
        d1[k] += m * v
        if d1[k] == 0:
            keys_to_delete.append(k)
    for k in keys_to_delete:
        del d1[k]

class SparseMatrix(sympy.SparseMatrix):

    def rref2(self, simplify=False):
        M = defaultdict(lambda: defaultdict(lambda: 0))
        for r, c, v in self.row_list():
            M[r][c] = v
        M = list(M.values())

        pivots = []
        r = 0
        c = 0
        nRows = len(M)
        nCols = self.shape[1]
        while r < nRows and c < nCols:
            row = M[r]
            if c not in row:
                for r2 in range(r + 1, nRows):
                    row2 = M[r2]
                    if c in row2:
                        M[r] = row2
                        M[r2] = row
                        row = row2
                        break
                else:
                    c += 1
                    continue
            pivots.append((r, c))
            row_c = row[c]
            for k in row:
                row[k] /= row_c
            r2 = r + 1
            while r2 < nRows:
                row2 = M[r2]
                if not c in row2:
                    r2 += 1
                    continue
                fma(row2, -row2[c], row)
                if len(row2) == 0:
                    nRows -= 1
                    del M[r2]
                    continue
                r2 += 1
            r += 1
            c += 1
            
        for (r, p) in pivots:
            row_p = M[r]
            for i in range(r):
                row = M[i]
                if p in row:
                    fma(row, -row[p], row_p)

        M2 = SparseMatrix(*self.shape, 0)
        for i, d in enumerate(M):
            for j, v in d.items():
                M2[i,j] = v

        pivots = tuple(p[1] for p in pivots)

        return M2, pivots


    def nullspace(self, simplify=False):
        if (max(*self.shape) < 10):
            reduced, pivots = self.rref(simplify=simplify)
        else:
            reduced, pivots = self.rref2(simplify=simplify)
        #reduced2, pivots2 = self.rref2(simplify=simplify)
        #assert reduced == reduced2, (reduced, reduced2)
        #assert pivots == pivots2, (pivots, pivots2)
        #assert reduced == reduced2, (reduced, reduced2)

        free_vars = [i for i in range(self.cols) if i not in pivots]

        basis = []
        for free_var in free_vars:
            # for each free variable, we will set it to 1 and all others
            # to 0.  Then, we will use back substitution to solve the system
            vec = [S.Zero]*self.cols
            vec[free_var] = S.One
            for piv_row, piv_col in enumerate(pivots):
                vec[piv_col] -= reduced[piv_row, free_var]
            basis.append(vec)
        return [self._new(self.cols, 1, b) for b in basis]


class BiMap:
    """Simple list like structure with fast dict-lookup

    The structure can append objects and supports some simple list interfaces.
    The lookup is fast since an internal dict stores the indices.
    """
    def __init__(self):
        self._list = list()
        self._dict = dict()

    def __contains__(self, value):
        return value in self._dict

    def __getitem__(self, index):
        return self._list[index]

    def append(self, value):
        """bm.append(hashable) -> None -- append hashable object to end"""
        self._dict[value] = len(self._list)
        self._list.append(value)

    def __len__(self):
        return len(self._list)

    def index(self, value):
        """bm.index(values) -> integer -- return index of value
        Raises ValueError if the values is not present.
        """
        try:
            return self._dict[value]
        except KeyError:
            print(self._dict)
            raise ValueError('{} is not in list'.format(value))

    def copy(self):
        """bm.copy() -> BiMap -- a shallow copy of bm"""
        tbm = BiMap()
        tbm._list = self._list.copy()
        tbm._dict = self._dict.copy()
        return tbm
