"""
The ``utilities`` module contains various support functions and classes.
"""

import pickle
import numpy as np
from scipy.linalg import eig
from string import ascii_lowercase, ascii_uppercase
from itertools import product
from ase import units
from ase.geometry import find_mic
from ase.neighborlist import NeighborList
from hiphive.core.force_constants import ForceConstants
from hiphive.io.logging import Progress

__all__ = ['Progress']


# TODO: Finish this class
class Cutoffs(dict):
    '''This is the start of a container to hold information related to cutoffs.

    Right now it only checks that the lower-order cutoffs are larger than
    the higher-order cutoffs.

    Parameters
    ----------
    cutoffs : list of floats
        list of cutoffs by order
    '''
    def __init__(self, cutoffs):
        for i in range(len(cutoffs) - 1):
            assert cutoffs[i] >= cutoffs[i + 1]
        _cutoffs = {order + 2: cutoff for order, cutoff in
                    enumerate(cutoffs)}
        self.update(_cutoffs)

    def save(self, fileobj):
        cutoffs = []
        for key in sorted(self):
            cutoffs.append(self[key])
        data = {'cutoffs': cutoffs}
        pickle.dump(data, fileobj)

    def load(fileobj):
        data = pickle.load(fileobj)
        return Cutoffs(data['cutoffs'])


def get_einsum_path(indices_list, optimize='optimal'):
    contr = []
    for indices in indices_list:
        arr = np.random.random((3,)*len(indices))
        contr.append(arr)
        contr.append(list(indices))
    path = np.einsum_path(*contr, optimize=optimize)
    return path[0]


def rotate_tensor(T, R):
    '''Equivalent to T_abc... = T_ijk... R_ia R_jb R_kc ... '''
    order = len(T.shape)
    einsum_input = [T, list(range(order))]
    for i in range(order):
        einsum_input.append(R)
        einsum_input.append([i, order + i])
    return np.einsum(*einsum_input)


def rotation_to_cart_coord(R, cell):
    '''Return the rotation matrix in cart coord given a cell metric '''
    return np.dot(np.dot(cell.T, R), np.linalg.inv(cell.T))


def get_wrapped_displacements(positions, ideal_positions, cell):
    '''Compute the smallest possible displacements from positions and
    ideal_positions given cell.

    Notes
    -----
    * uses `find_mic` from ASE
    * assumes `pbc=[True, True, True]`.

    Parameters
    ----------
    positions : array
        positions array
    ideal_positions : array
        ideal positions from which displacements are computed
    cell : array
        cell with shape (3,3)

    Returns
    -------
    array
        array with wrapped displacements
    '''

    displacements = []
    for pos, ideal_pos in zip(positions, ideal_positions):
        v_ij = np.array([pos - ideal_pos])
        displacements.append(find_mic(v_ij, cell, pbc=True)[0][0])
    return np.array(displacements)


def get_geometrical_radius(positions):
    '''Compute the geometrical size of a 3-dimensional point cloud. The
    geometrical size is defined as the average distance to the geometric
    center.

    Parameters
    ----------
    positions : list of 3-dimensional vectors
        positions of points in cloud

    Returns
    -------
    float
        geometric size of point cloud
    '''
    geometric_center = np.mean(positions, axis=0)
    return np.mean(np.sqrt(np.sum((positions - geometric_center)**2, axis=1)))


def get_maximum_distance(positions):
    '''Compute the maximum distance between any two points in a 3-dimensional
    point cloud. This is equivalent to the "size" criterion used when imposing
    a certain (pair) cutoff criterion during construction of a set of clusters.

    Parameters
    ----------
    positions : list of 3-dimensional vectors
        positions of points in cloud

    Returns
    -------
    float
        maximum distance betwee any two points
    '''
    if len(positions) == 0:
        return 0.0
    max_distance = 0.0
    for pt1 in positions[:-1]:
        for pt2 in positions[1:]:
            max_distance = max(max_distance, np.linalg.norm(pt1 - pt2))
    return max_distance


def find_pos_in_array(pos, pos_array, dist_tol=1e-5):
    '''Return index of an entry specified by value in a list or an array.

    Parameters
    ----------
    pos : list/NumPy array
        target value
    pos_array : list of lists/NumPy arrays
        list/array to search
    dist_tol : float
        tolerance imposed during testing

    Returns
    -------
    int
        index of matching entry in pos_array; None if no match has been found
    '''

    diff = np.abs(pos_array - pos).sum(axis=1)
    ind = np.argmin(diff)
    if diff[ind] < dist_tol:
        return ind
    else:
        print('Could not find pos in array')
        return None


def is_cutoff_allowed(atoms, cutoff):
    ''' Checks if atoms is compatible with cutoff

    Parameters
    ----------
    atoms : ASE Atoms object
        structure used for checking compatibility with cutoff
    cutoff : float
        cutoff to be tested

    Returns
    -------
    bool
        True if cutoff compatible with atoms object, else False
    '''
    nbrlist = NeighborList(cutoffs=[cutoff / 2] * len(atoms), skin=0,
                           self_interaction=False, bothways=True)
    nbrlist.update(atoms)

    for i in range(len(atoms)):
        neighbors, _ = nbrlist.get_neighbors(i)
        if i in neighbors:
            return False
        if len(neighbors) != len(set(neighbors)):
            return False
    return True


def estimate_maxmium_cutoff(atoms, max_iter=11):
    ''' Estimates the maximum possible cutoff given the atoms object

    Parameters
    ----------
    atoms : ASE Atoms object
        structure used for checking compatibility with cutoff
    max_iter : int
        number of iterations in binary search
    '''

    # First upper boundary of cutoff
    upper_cutoff = min(np.linalg.norm(atoms.cell, axis=1))

    # generate all possible offsets given upper_cutoff
    nbrlist = NeighborList(cutoffs=[upper_cutoff / 2] * len(atoms), skin=0,
                           self_interaction=False, bothways=True)
    nbrlist.update(atoms)
    all_offsets = []
    for i in range(len(atoms)):
        _, offsets = nbrlist.get_neighbors(i)
        all_offsets.extend([tuple(offset) for offset in offsets])

    # find lower boundary and new upper boundary
    unique_offsets = set(all_offsets)
    unique_offsets.discard((0, 0, 0))
    upper = min(np.linalg.norm(np.dot(offset, atoms.cell))
                for offset in unique_offsets)
    lower = upper / 2.0

    # run binary search between the upper and lower bounds
    for _ in range(max_iter):
        cutoff = (upper + lower) / 2
        if is_cutoff_allowed(atoms, cutoff):
            lower = cutoff
        else:
            upper = cutoff
    return lower


def assert_acoustic_sum_rules(fcs, order=None, tol=1e-6):
    ''' Asserts that acoustic sum rules are enforced for fcs

    Parameters
    ----------
    fcs : ForceConstants object
        force constants
    order : int, Optional
        specifies which order to check, if None all are checked

    Asserts
    -------
    This will yield assert error if sum rules are not enforced.
    '''

    # setup orders
    if order is None:
        orders = fcs.orders
    else:
        if order not in fcs.orders:
            raise ValueError('Order not available in FCS')
        orders = [order]

    atomic_indices = range(fcs.natoms)
    for order in orders:
        assert_msg = 'Acoustic sum rule order {} not enforced for atom' + \
            ' {}'*(order-1) + ' x'
        for ijk in product(atomic_indices, repeat=order-1):
            fc_sum_ijk = np.zeros((3, )*order)
            for l in atomic_indices:
                cluster = ijk + (l, )
                fc_sum_ijk += fcs[cluster]
            assert np.linalg.norm(fc_sum_ijk) < tol, \
                assert_msg.format(order, *ijk)


def compute_gamma_frequencies(fc2, masses):
    ''' Computes gamma frequencies using second order force constants

    Assumes fc2 is in eV/A2

    Parameters
    ----------
    fc2 : ForceConstants object, NumPy array
        Second order force constants
    masses : list
        list of masses for each atom

    Returns
    -------
    gamma_frequencies : NumPy array
        array of gamma frequencies in THz
    '''

    # get fc2_array
    if isinstance(fc2, ForceConstants):
        fc2 = fc2.get_fc_array(order=2)

    N = fc2.shape[0]
    assert len(masses) == N, 'masses not compatible with fc2'
    mass_matrix = np.sqrt(np.outer(masses, masses))

    # divide with mass matrix
    fc2_tmp = np.zeros((N, N, 3, 3))
    for pair in product(range(N), repeat=2):
        fc2_tmp[pair] = fc2[pair] / mass_matrix[pair]

    # reshape into matrix and solve eigenvalues
    fc2_tmp = fc2_tmp.transpose([0, 2, 1, 3]).reshape(N * 3, N * 3)
    eigen_vals, _ = eig(fc2_tmp)
    eigen_vals *= 1e20 / units.J * units.kg  # [1/s**2]
    eigen_vals.sort()

    # if negative eigenval, set frequency to negative
    gamma_frequencies = []
    for val in eigen_vals.real:
        if val >= 0:
            gamma_frequencies.append(np.sqrt(val))
        else:
            gamma_frequencies.append(-np.sqrt(np.abs(val)))

    # Sort and convert to THz
    gamma_frequencies = np.array(gamma_frequencies) / 1e12 / (2 * np.pi)
    gamma_frequencies.sort()
    return gamma_frequencies


def symbolize_force_constant(fc, tol=1e-10):
    '''Carry out a symbolic symmetrization of a force constant tensor.

    Parameters
    ----------
    fc : NumPy array
        force constant tensor
    tol : float
        tolerance used to decide whether two elements are identical

    Returns
    -------
    NumPy array
        symbolic representation of force constant matrix
    '''

    fc_int = np.round(fc / tol).astype(int)

    fc_chars = np.empty(fc_int.shape, dtype=object).flatten()
    all_chars = ascii_lowercase + ascii_uppercase
    lookup_chars = {}
    for i, val in enumerate(fc_int.flatten()):
        if val == 0:
            fc_chars[i] = 0
        elif val in lookup_chars.keys():
            fc_chars[i] = lookup_chars[val]
        elif -val in lookup_chars.keys():
            fc_chars[i] = '-{:}'.format(lookup_chars[-val])
        else:
            lookup_chars[val] = all_chars[len(lookup_chars.keys())]
            fc_chars[i] = lookup_chars[val]
    return fc_chars.reshape(fc_int.shape)


def atoms_equals(atoms1, atoms2, tol=1e-10):
    ''' Compare if two atoms are equals within some tolerance

    Parameters
    ----------
    atoms1 : ASE Atoms object
        atoms object 1
    atoms2 : ASE Atoms object
        atoms object 2

    Returns
    -------
    bool
        True if atoms are equal, else False
    '''

    # pbc
    if not all(atoms1.pbc == atoms2.pbc):
        return False

    # cell
    if not np.allclose(atoms1.cell, atoms2.cell, atol=tol, rtol=0.0):
        return False

    # arrays
    if not len(atoms1.arrays.keys()) == len(atoms2.arrays.keys()):
        return False
    for key, array1 in atoms1.arrays.items():
        if key not in atoms2.arrays.keys():
            return False
        if not np.allclose(array1, atoms2.arrays[key], atol=tol, rtol=0.0):
            return False

    # passed all test, atoms must be equal
    return True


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
