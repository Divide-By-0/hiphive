"""This module contains various functions and classes with utility like uses

Classes
-------
* Cutoffs - Handles orders and cutoffs for clusters/force constants
* Progress - Implements a progress bar like functionality

Functions
---------
* rotate_tensor - rotates a tensor into a different basis
* check_halfL - checks whether a given cutoff can be contained within a cell
* rotation_to_cart_coord - Rotates a force constant to Carteesian coordinates
* get_wrapped_displacements - Computes the displacements of atoms from lattice
* get_geometrical_radius - Gets the geometrical radius of a cluster
* get_maximum_distance - Gets the maximum distance within a cluster
* find_pos_in_array - finds a position within a list of positions
* symbolize_force_constant - Makes a numerical force constant symbolic
* atoms_equals - Compares two atoms objects in varius ways

"""
import ase
import pickle
import numpy as np
from string import ascii_lowercase, ascii_uppercase
from timeit import default_timer as timer
from itertools import product
from ase.geometry import find_mic
from ase.neighborlist import NeighborList


# TODO: Finish this class
class Cutoffs(dict):
    '''This is the start of a container hold info related to cutoffs

    Right now it only checks that lower order cutoffs are larger than higher
    order cutoffs.

    Paramters
    ---------
    cutoffs : list
        list of cutoffs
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


# TODO: Fix this class
class Progress:
    '''Progress bar like functionality
    '''
    def __init__(self, tot, points=10):
        self._tot = tot
        self._points = points
        self._progress = 0
        self._nPoints = 0
        self._start = timer()

    def tick(self):
        self._progress += 1
        diff = (int((self._progress / self._tot) / (1 / self._points))
                - self._nPoints)
        if diff > 0:
            self._print_points(diff)
            self._nPoints += diff

    def close(self):
        for i in range(self._points - self._nPoints):
            self._print_points(1)
        print(' {:.3f}s'.format(timer() - self._start), flush=True)

    def _print_points(self, diff):
        for i in range(diff):
            print('.', end='', flush=True)


def get_einsum_path(indices_list, optimize='optimal'):
    contr = []
    for indices in indices_list:
        arr = np.random.random((3,)*len(indices))
        contr.append(arr)
        contr.append(list(indices))
    path = np.einsum_path(*contr, optimize=optimize)
    return path[0]


def rotate_tensor(T, R):
    '''Equivalent to T_abc... = T_ijk... R_ia R_jb R_kc ...
    '''
    order = len(T.shape)
    einsum_input = [T, list(range(order))]
    for i in range(order):
        einsum_input.append(R)
        einsum_input.append([i, order + i])
    return np.einsum(*einsum_input)


def check_HalfL(cell, cutoff):
    '''Checks if the cell is compatible with the metric

    The cutoff is half the distance to itself. E.g. for a cubic system with
    a=1, calling with cutoff 0.51 would return False but 0.49 would return True

    Parameters
    ----------
    cell : 3x3 ndarray
        The cell metric
    cutoff : float
        The range cutoff

    Returns
    -------
    bool
        True if the cell is compatible, False if not
    '''
    atoms = ase.Atoms(cell=cell, positions=[[0, 0, 0]], pbc=True)
    nl = NeighborList(cutoffs=[cutoff], skin=0, self_interaction=True,
                      bothways=True)
    nl.update(atoms)
    print(nl.get_neighbors(0))
    if len(nl.get_neighbors(0)[0]) == 2:
        return True
    else:
        return False


def rotation_to_cart_coord(R, cell):
    '''Return the rotation matrix in cart coord given a cell metric
    '''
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
    pos : list/numpy array
        target value
    pos_array : list of lists/numpy arrays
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


def assert_acoustic_sum_rules(fcs, order=None, atom_index=None, tol=1e-6):
    ''' Asserts that acoustic sum rules are enforced for fcs

    Parameters
    ----------
    fcs : ForceConstants object
        force constants
    order : int, Optional
        specifies which order to check, if None all are checked
    atom_index : int, Optional
        specifies a specific atom for which the sum rules are checked, if None
        all are checked

    Asserts
    -------
    This will yield assert error if sum rules are not enforced.
    '''

    # setup orders
    if order is None:
        orders = fcs.orders
    else:
        if order not in fcs.orders:
            print('Order not available in FCS')
            return None
        orders = [order]

    # setup check_indices (indices to be checked)
    atomic_indices = range(fcs.natoms)
    if atom_index is None:
        check_indices = atomic_indices
    else:
        if atom_index not in atomic_indices:
            print('Atom index not available in FCS')
            return None
        check_indices = [atom_index]

    assert_msg = 'Acoustic sum rule order {} not enforced for atom {}'
    for order in orders:
        for i in check_indices:
            fc_sum_i = np.zeros((3, )*order)
            for jkl in product(*[atomic_indices]*(order-1)):
                cluster = (i, ) + jkl
                fc_sum_i += fcs[cluster]
            assert np.linalg.norm(fc_sum_i) < tol, assert_msg.format(order, i)


def symbolize_force_constant(fc, tol=1e-10):
    '''Carry out a symbolic symmetrization of a force constant tensor.

    Parameters
    ----------
    fc : numpy array
        force constant tensor
    tol : float
        tolerance used to decide whether two elements are identical

    Returns
    -------
    ndarray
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
    ''' Compare if two atoms are equals within some tolerance '''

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

    # passed all test
    return True
