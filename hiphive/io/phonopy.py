'''This module provides functions for reading and writing data files
in phonopy and phono3py formats.
'''

import h5py
import numpy as np
from itertools import product
from hiphive.core.force_constants import ForceConstants
from hiphive.io.logging import hiphive_logger

logger = hiphive_logger.getChild('io_phonopy')


def read_phonopy_fc2(filename):
    '''Parse a second order force constant file in phonopy ``FORCE_CONSTANTS``
    format.

    Parameters
    ----------
    filename : str
        input file name

    Returns
    -------
    numpy array
        second order force constant matrix with shape (`N`, `N`, 3, 3) where
        `N` is the number of atoms
    '''

    with open(filename, 'r') as f:
        lines = f.readlines()
        for n, line in enumerate(lines):
            flds = line.split()
            if len(flds) == 1:  # first line in fc2 file
                Natoms = int(flds[0])
                fc2 = np.empty((Natoms, Natoms, 3, 3)) * np.nan
            elif len(flds) == 2:
                i = int(flds[0]) - 1  # phonopy index starts with 1
                j = int(flds[1]) - 1
                for x in range(3):
                    fc_row = lines[n + x + 1].split()
                    for y in range(3):
                        fc2[i][j][x][y] = float(fc_row[y])
    return fc2


def write_phonopy_fc2(filename, fc2):
    '''Write second order force constant matrix in phonopy ``FORCE_CONSTANTS``
    format.

    Parameters
    ----------
    filename : str
        output file name
    fc2 : ForceConstants/dictionary/numpy array
        second order force constant matrix; dict should contain second order
        force constants (others will be ignored) and be sparse in permutations
     '''

    if isinstance(fc2, ForceConstants):
        fc2_array = fc2.get_fc_array(order=2)
    if isinstance(fc2, dict):
        fcs = ForceConstants(fc2)
        fc2_array = fcs.get_fc_array(order=2)
    elif isinstance(fc2, np.ndarray):
        fc2_array = fc2
    else:
        raise ValueError('fc2 should be dict or np.ndarray')

    Natoms = fc2_array.shape[0]
    assert fc2_array.shape == (Natoms, Natoms, 3, 3)

    with open(filename, 'w') as f:
        f.write('{:}\n'.format(Natoms))
        for i, j in product(range(Natoms), range(Natoms)):
            fc2_ij = fc2_array[(i, j)]
            assert fc2_ij.shape == (3, 3), fc2_ij.shape
            f.write('{:-5d}{:5d}\n'.format(i + 1, j + 1))
            for row in fc2_ij:
                f.write((3*'{:19.15f}'+'\n').format(*tuple(row)))


def read_phonopy_fc2_hdf5(filename):
    '''Parse a second order force constant file in phonopy hdf5 format.

    Parameters
    ----------
    filename : str
        input file name

    Returns
    -------
    numpy array
        second order force constant matrix; usually this array should have the
        shape (`N`, `N`, 3, 3) where `N` is the number of atoms
    '''
    with h5py.File(filename, 'r') as hf:
        if 'force_constants' in hf.keys():
            fc2 = hf['force_constants'][:]
        elif 'fc2' in hf.keys():
            fc2 = hf['fc2'][:]
        else:
            logger.warning('Could not find fc2 data in file %s' % filename)
            return
    return fc2


def write_phonopy_fc2_hdf5(filename, fc2):
    '''Write second order force constant matrix in phonopy hdf5 format.

    Parameters
    ----------
    filename : str
        output file name
    fc2 : ForceConstants/dictionary/numpy array
        second order force constant matrix; If dict it may contain other order
        force constants aswell since these are filterd, however should be
        sparse in permutations
    '''

    if isinstance(fc2, ForceConstants):
        fc2_array = fc2.get_fc_array(order=2)
    if isinstance(fc2, dict):
        fcs = ForceConstants(fc2)
        fc2_array = fcs.get_fc_array(order=2)
    elif isinstance(fc2, np.ndarray):
        fc2_array = fc2

    with h5py.File(filename, 'w') as hf:
        hf.create_dataset('fc2', data=fc2_array)
        hf.flush()


def read_phonopy_fc3_hdf5(filename):
    '''Parse a third order force constant file in phonopy hdf5 format.

    Parameters
    ----------
    filename : str
        input file name

    Returns
    -------
    numpy array
        third order force constant matrix
    '''
    with h5py.File(filename, 'r') as hf:
        fc3 = hf['fc3'][:]
    return fc3


def write_phonopy_fc3_hdf5(filename, fc3):
    '''Write third order force constant matrix in phonopy hdf5 format.

    Parameters
    ----------
    filename : str
        output file name
    fc3 : dictionary/numpy array
        third order force constant matrix; if dict it may contain other order
        force constants aswell since these are filterd, however should be
        sparse in permutations
    '''

    if isinstance(fc3, ForceConstants):
        fc3_array = fc3.get_fc_array(order=3)
    if isinstance(fc3, dict):
        fcs = ForceConstants(fc3)
        fc3_array = fcs.get_fc_array(order=3)
    elif isinstance(fc3, np.ndarray):
        fc3_array = fc3

    with h5py.File(filename, 'w') as hf:
        hf.create_dataset('fc3', data=fc3_array)
        hf.flush()
