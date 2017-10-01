import h5py
import numpy as np
from itertools import product


def read_phonopy_fc2(fc_file):
    """ Parses phonopy 2nd order force constant file """

    with open(fc_file, 'r') as f:
        lines = f.readlines()
        Natoms = int(lines[0].split()[0])  # First line in fc2 file
        fc2 = np.empty((Natoms, Natoms, 3, 3)) * np.nan

        for n, line in enumerate(lines):
            flds = line.split()
            if len(flds) == 2:
                i = int(flds[0]) - 1  # phonopy index starts with 1
                j = int(flds[1]) - 1
                for x in range(3):
                    fc_row = lines[n + x + 1].split()
                    for y in range(3):
                        fc2[i][j][x][y] = float(fc_row[y])

    return fc2


def write_phonopy_fc2(fc_file, fc2):
    """ Writes second order force constants in phonopy FORCE_CONSTANT format.

    Parameters
    -----------
    fc_file : str
        filename
    fc2 : dict/np.array
        should all important permutations of force constants

    """

    if isinstance(fc2, dict):
        Natoms = np.max(np.array(list(fc2.keys()))) + 1
    elif isinstance(fc2, np.ndarray):
        Natoms = fc2.shape[0]
        assert fc2.shape == (Natoms, Natoms, 3, 3)
    else:
        raise ValueError('fc2 should be dict or np.ndarray')

    with open(fc_file, 'w') as f:
        f.write('%d\n' % Natoms)
        for i, j in product(range(Natoms), range(Natoms)):
            try:
                fc2_ij = fc2[(i, j)]
                assert fc2_ij.shape == (3, 3), fc2_ij.shape
            except KeyError:
                fc2_ij = np.zeros((3, 3))
            f.write('%-5d%5d\n' % (i + 1, j + 1))

            for row_ind in range(3):
                f.write('%19.15f   %19.15f   %19.15f\n' % tuple(fc2_ij[row_ind, :]))


def read_phonopy_fc2_hdf5(fc_file):
    with h5py.File(fc_file, 'r') as hf:
        fc2 = hf['fc2'][:]
    return fc2


def read_phonopy_fc3_hdf5(fc_file):
    with h5py.File(fc_file, 'r') as hf:
        fc3 = hf['fc3'][:]
    return fc3


def write_phonopy_fc2_hdf5(fc_file, fc2):
    """ Writes second order force constants in phonopy hdf5 format.

    Parameters
    -----------
    fc_file : str
        filename
    fc2 : dict/np.array
        should all important permutations of force constants

    """

    if isinstance(fc2, dict):
        Natoms = np.max(np.array(list(fc2.keys()))) + 1
        fc2_padded = np.zeros((Natoms, Natoms, 3, 3))
        for pair, fc in fc2.items():
            fc2_padded[pair] = fc
        fc2 = fc2_padded

    with h5py.File(fc_file, 'w') as hf:
        hf.create_dataset('fc2', data=fc2)
        hf.flush()


def write_phonopy_fc3_hdf5(fc_file, fc3_dict):
    """ Writes third order force constants in phonopy hdf5 format.

    fc3_dict should hold all permutations over all triplets
    """

    Natoms = np.max(np.array(list(fc3_dict.keys()))) + 1
    fc3_padded = np.zeros((Natoms, Natoms, 3, 3))
    for triplet, fc in fc3_dict.items():
        fc3_padded[triplet] = fc

    with h5py.File(fc_file, 'w') as hf:
        hf.create_dataset('fc3', data=fc3_padded)
        hf.flush()
