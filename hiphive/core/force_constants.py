'''
This module provides functionality for storing and handling of force constants
'''
import numpy as np
from itertools import permutations, product


class ForceConstants:
    ''' Container class for force constants

    Attributes
    ----------
    _fc_dict : dict
        dict which holds all forceconstants with clusters as keys and the
        respective forceconstant as value
     '''

    def __init__(self, fc_dict=None, cluster_groups=None, fc_list=None):
        ''' Force constant init

        Either specify fc_dict or both cluster_groups and fc_list.

        Parameters
        ----------
        fc_dict : dict
            dict which holds all forceconstants with clusters as keys and the
            respective forceconstant as value
        cluster_groups : list
            list of groups of clusters, clusters in the same group should have
            identical force constants.
        fc_list : list
            list of force constants, one force constant for each cluster group
        '''

        # setup fc_dict
        if fc_dict is None:
            self._setup_fc_dict(cluster_groups, fc_list)
            self._sparse = True
        else:
            self._fc_dict = fc_dict
            self._sparse = False

        orders = np.unique([len(c) for c in self._fc_dict.keys()])
        self._orders = orders.tolist()
        atom_indices = [ind for c in self._fc_dict.keys() for ind in c]
        self._natoms = np.max(atom_indices) + 1
        self._allowed_atoms = set(range(self.natoms))

    def _setup_fc_dict(self, cluster_groups, fc_list):
        ''' Setup fc_dict from cluster_groups and fc_list '''
        if cluster_groups is None or fc_list is None:
            raise ValueError('Invalid input')
        assert len(cluster_groups) == len(fc_list)

        fc_dict = {}
        for clusters, fc in zip(cluster_groups, fc_list):
            for cluster in clusters:
                permutation = np.argsort(cluster)
                cluster = tuple(sorted(cluster))
                assert cluster not in fc_dict.keys(), 'Duplicate cluster'
                fc_dict[cluster] = fc.transpose(permutation)

        self._fc_dict = fc_dict

    def get_fc_array(self, order):
        ''' Return fcs in array format for specific order

        Parameters
        ----------
        order : int
            fcs returned for this order

        Returns
        -------
        numpy array
            numpy array with shape (Natoms,)*order + (3,)*order
        '''
        if order not in self.orders:
            raise ValueError('Order not in orders')

        fc_array = np.zeros((self.natoms,)*order + (3,)*order)
        for c, fc in self.get_fc_dict(order=order, permutations=True).items():
            fc_array[c] = fc
        return fc_array

    def get_fc_dict(self, order=None, permutations=False):
        ''' Return force constant dictionary for one specific order

        Parameters
        ----------
        order : int
            fcs returned for this order
        permutations : bool
            if True returns all permutations of cluster, else only force
            constants for sorted cluster

        Returns
        -------
        dict
            dictionary with keys corresponding to clusters and values to the
            respective force constant
         '''

        # Return all fcs
        if order is None:
            if not permutations:
                return self._fc_dict
            else:
                fc_dict = {}
                for c, fc in self._fc_dict.items():
                    for c_perm, fc_perm in get_permuted_fcs(c, fc).items():
                        fc_dict[c_perm] = fc_perm
                return fc_dict

        if order not in self.orders:
            raise ValueError('Order not in orders')

        # Return fcs for specific order
        fc_order = {}
        for c, fc in self._fc_dict.items():
            if len(c) == order:
                if permutations:
                    for c_perm, fc_perm in get_permuted_fcs(c, fc).items():
                        fc_order[c_perm] = fc_perm
                else:
                    fc_order[c] = fc
        return fc_order

    def __getitem__(self, cluster):
        if isinstance(cluster, (tuple, list)):
            if len(cluster) not in self.orders:
                raise ValueError('Cluster order not in orders')
            if len(self._allowed_atoms.intersection(set(cluster))) != \
                    len(set(cluster)):
                print(cluster, self._allowed_atoms)
                raise ValueError('Cluster outside range of atomic indices')

            try:
                sorted_cluster = tuple(sorted(cluster))
                if cluster == sorted_cluster:
                    return self._fc_dict[cluster]
                inv_perm = np.argsort(np.argsort(cluster))
                return self._fc_dict[sorted_cluster].transpose(inv_perm)
            except KeyError:
                return np.zeros((3,)*len(cluster))
        else:
            raise ValueError('Cluster must be tuple or list')

    @property
    def natoms(self):
        ''' int : Number of atoms (maximum index in a cluster +1) '''
        return self._natoms

    @property
    def orders(self):
        ''' list : List of the orders for which force constants exists '''
        return self._orders

    @property
    def sparse(self):
        ''' bool : If true means that the object was initialized with sparse
        data '''
        return self._sparse

    def __len__(self):
        return len(self._fc_dict)

    def __str__(self):
        s = []
        if len(self) > 30:
            c_list = sorted(self._fc_dict.keys(), key=lambda c: (len(c), c))
            for c in c_list[:10]:
                s.append(_repr_fc(c, self[c]))
            s.append('...')
            for c in c_list[-10:]:
                s.append(_repr_fc(c, self[c]))
        else:
            for c in sorted(self._fc_dict.keys(), key=lambda c: (len(c), c)):
                s.append(_repr_fc(c, self[c]))
        return '\n'.join(s)

    def __repr__(self):
        return str(self)


def _repr_fc(cluster, fc):
    ''' representation for single cluster and its fc '''
    s = 'Cluster {}\n'.format(cluster)
    s += str(fc)
    return s


def get_permuted_fcs(cluster, fc):
    '''Generate all permutations of cluster and their force constant given a
    single cluster and its force constant.

    Parameters
    ----------
    cluster : tuple
        tuple of ints
    fc : numpy array
        force constant for cluster

    Returns
    -------
    dict
        dict with keys corresponding to clusters and values to their force
        constant
    '''
    fc_dict = {}
    fc = fc.transpose(np.argsort(cluster))
    for perm_cluster in set(permutations(cluster)):
        inv_perm = np.argsort(np.argsort(perm_cluster))
        fc_perm = fc.transpose(inv_perm)
        fc_dict[perm_cluster] = fc_perm
    return fc_dict


def fc_array_to_dict(fc_array, cut_tol=1e-8):
    '''Convert a force constant from array to dictionary format.

    Parameters
    ----------
    fc_array : array
        force constant array for one order
    cut_tol : float
        tolerance for which force constants to keep in dict

    Returns
    -------
    dict
        sparse dictionary with keys corresponding to clusters and values to the
        respective force constant
    '''

    fc_dict = {}
    Natoms = fc_array.shape[0]
    order = len(fc_array.shape) // 2
    assert fc_array.shape == (Natoms,)*order + (3,)*order

    for cluster in product(*[range(Natoms)]*order):
        if np.linalg.norm(fc_array[cluster]) > cut_tol:
            if cluster == tuple(sorted(cluster)):
                fc_dict[cluster] = fc_array[cluster]
    return fc_dict
