"""
This module provides functionality for storing and handling of force constants
"""
import numpy as np
from abc import ABC, abstractmethod
from itertools import product
from ase.io import read
from hiphive import io


class ForceConstants(ABC):

    def __init__(self, supercell):
        self._supercell = supercell.copy()

    @abstractmethod
    def __getitem__(self):
        pass

    @property
    def n_atoms(self):
        return len(self.supercell)

    @property
    def supercell(self):
        return self._supercell

    @classmethod
    def from_arrays(cls, supercell, fc2_array=None, fc3_array=None):
        """ Construct FCS from numpy arrays. """
        if fc2_array is None and fc3_array is None:
            raise ValueError('please provide force constant arrays')

        if fc2_array is None:
            fc2_dict = dict()
        else:
            fc2_dict = array_to_dense_dict(fc2_array)

        if fc3_array is None:
            fc3_dict = dict()
        else:
            fc3_dict = array_to_dense_dict(fc3_array)

        fc_dict = {**fc2_dict, **fc3_dict}
        return cls.from_dense_dict(fc_dict, supercell)

    @classmethod
    def from_sparse_dict(cls, fc_dict, supercell):
        """ Assumes label symmetries, meaning only one cluster for each
        permuation should be included """
        return SortedForceConstants(fc_dict, supercell=supercell)

    @classmethod
    def from_dense_dict(cls, fc_dict, supercell):
        """ All permutations of clusters must be listed, if label symmetries
        are fullfilled, use SortedForceConstants """
        if check_label_symmetries(fc_dict):
            fc_sparse_dict = dense_dict_to_sparse_dict(fc_dict)
            return SortedForceConstants(fc_sparse_dict, supercell=supercell)
        else:
            return RawForceConstants(fc_dict, supercell=supercell)

    @classmethod
    def read_phonopy(cls, sposcar_fname, fc2_fname=None, fc3_fname=None, fc2_format=None):

        if fc2_fname is None and fc3_fname is None:
            raise ValueError('please specify a force constant file')

        if fc2_fname is None:
            fc2_array = None
        else:
            fc2_array = io.phonopy.read_phonopy_fc2(fc2_fname, format=fc2_format)

        if fc3_fname is None:
            fc3_array = None
        else:
            fc3_array = io.phonopy.read_phonopy_fc3(fc3_fname)

        supercell = read(sposcar_fname)
        return cls.from_arrays(fc2_array, fc3_array, supercell)

    def get_fc_array(self, order, format='phonopy'):
        """ Returns force constants in array format for specified order.

        Parameters
        ----------
        order : int
            force constants for this order will be returned
        format : str
            specify which format (shape) the NumPy array should have,
            possible values are `phonopy` and `ase`

        Returns
        -------
        numpy.ndarray
            NumPy array with shape `(N,)*order + (3,)*order` where `N` is
            the number of atoms
        """
        if order not in self.orders:
            raise ValueError('Order not in orders')
        if format not in ['ase', 'phonopy']:
            raise ValueError('Format must be either ase or phonopy')

        # generate fc array for phonopy format
        fc_array = np.zeros((self.n_atoms, ) * order + (3, ) * order)
        for cluster in product(range(self.n_atoms), repeat=order):
            fc_array[cluster] = self[cluster]

        if format == 'ase':
            if order != 2:
                raise ValueError('ASE format works only for order 2')
            return fc_array.transpose([0, 2, 1, 3]).reshape(
                self.n_atoms * 3, self.n_atoms * 3)
        else:
            return fc_array


class SortedForceConstants(ForceConstants):
    """ Forceconstants with label symmetries. """

    def __init__(self, fc_dict, supercell):
        self._fc_dict = fc_dict
        self._orders = list(set(len(c) for c in self._fc_dict.keys()))
        super().__init__(supercell)

    def __getitem__(self, cluster):
        sorted_cluster = tuple(sorted(cluster))

        # cluster not in fcs
        if sorted_cluster not in self._fc_dict.keys():
            return np.zeros((3,)*len(cluster))

        # return fc for the unsorted cluster
        inv_perm = np.argsort(np.argsort(cluster))
        return self._fc_dict[sorted_cluster].transpose(inv_perm)

    @property
    def orders(self):
        """ list : orders for which force constants exist """
        return self._orders.copy()


class RawForceConstants(ForceConstants):

    def __init__(self, fc_dict, supercell):
        self._fc_dict = fc_dict
        self._orders = list(set(len(c) for c in self._fc_dict.keys()))
        super().__init__(supercell)

    def __getitem__(self, cluster):
        if cluster not in self._fc_dict.keys():
            return np.zeros((3,)*len(cluster))
        return self._fc_dict[cluster]

    @property
    def orders(self):
        """ list : orders for which force constants exist """
        return self._orders.copy()


def array_to_dense_dict(fc_array):
    """ Construct a dense dict from an fc array in phonopy format. """

    # sanity check
    n_atoms = fc_array.shape[0]
    order = int(len(fc_array.shape) / 2)
    if fc_array.shape != (n_atoms, ) * order + (3, ) * order:
        raise ValueError('fc array has bad shape')

    # construct dense dict
    fc_dict = dict()
    for cluster in product(range(n_atoms), repeat=order):
        fc_dict[cluster] = fc_array[cluster]
    return fc_dict


def check_label_symmetries(fc_dict):
    """ check label symmetries for dense fc dict """
    return False


def dense_dict_to_sparse_dict(fc_dict):
    """ Converts dense dict to sparse dict """
    pass
