'''
The ``io.lammps`` module provides functions for reading and writing data files
in lammps dump format.

Todo:
Cubic cells
Multiple snapshot
Consider if these functions are really needed in HiPhive
'''


import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from ase.geometry import find_mic
from hiphive.core.utilities import get_wrapped_displacements


def read_forcedisp_dump(filename):
    """Parse a lammps dump file with forces and displacements.

    The lammps dump file must contain fields that specify the unwrapped
    coordinates (`xu`, `yu`, `zu`), the displacements (`dx`, `dy`, `dz`), and
    the forces (`fx`, `fy`, `fz`).

    Parameters
    ----------
    filename : str
        name of the input file

    Returns
    -------
    ASE Atoms object
        atomic configuration with two new arrays representing forces and
        displacements

    Todo
    ----
    At present only cubic cells are supported and periodic boundary conditions
    are assumed to apply. Also the method reads only single snapshots.
    """

    with open(filename, 'r') as f:
        lines = f.readlines()
        cell = None
        for i, line in enumerate(lines):
            if 'ITEM: BOX BOUNDS pp pp pp' in line:
                cell = np.zeros((3, 3))
                for j, n in enumerate(range(i+1, i+4)):
                    cell[j][j] = float(lines[n].split()[1])
                    cell[j][j] -= float(lines[n].split()[0])

            if 'ITEM: ATOMS' in line:
                flds = line.split()
                col_inds = {fld: flds.index(fld)-2 for fld in flds}
                keys = col_inds.keys()

                assert ('xu' in keys and 'yu' in keys and 'zu' in keys)
                assert ('dx' in keys and 'dy' in keys and 'dz' in keys)
                assert ('fx' in keys and 'fy' in keys and 'fz' in keys)
                break
        else:
            raise IOError('Could not find ITEM: ATOMS line')
    if cell is None:
        raise IOError('Could not read cell')

    data = np.loadtxt(filename, skiprows=i+1)
    types = data[:, col_inds['type']].astype(int)
    symbols = [chemical_symbols[number] for number in types]
    positions = np.stack((data[:, col_inds['xu']], data[:, col_inds['yu']],
                          data[:, col_inds['zu']]), axis=1)
    displacements = np.stack((data[:, col_inds['dx']], data[:, col_inds['dy']],
                             data[:, col_inds['dz']]), axis=1)
    forces = np.stack((data[:, col_inds['fx']], data[:, col_inds['fy']],
                       data[:, col_inds['fz']]), axis=1)

    atoms = Atoms(cell=cell, positions=positions, pbc=True, symbols=symbols)
    atoms.new_array('forces', forces)
    atoms.new_array('displacements', displacements)
    return atoms


def write_lammps_dump_with_disp_forces(filename, atoms):
    """ Write atomic configuration to output file in lammps format.

    This method assumes displacements are stored in atoms object as array. If
    forces are not found in atoms.arrays then ``atoms.get_forces()`` is used.
    In addition to the standard fields the output file will contain the atomic
    forces and displacements.

    Parameters
    ----------
    filename : str
        name of output file
    atoms : ASE Atoms object
        input configuration

    Todo
    ----
    At present only cubic cells are supported and periodic boundary conditions
    are assumed to apply. Also the method writes only single snapshots.
    """

    # Only cubic cells allowed :(
    if abs(np.prod(np.diag(atoms.cell)) - atoms.get_volume()) > 1e-6:
        raise ValueError('Cell not cubic, please rewrite this function')

    positions = atoms.positions
    numbers = atoms.numbers
    displacements = atoms.get_array('displacements')

    if 'forces' in atoms.arrays.keys():
        forces = atoms.get_array('forces')
    elif atoms.calc is not None:
        forces = atoms.get_forces()
    else:
        raise ValueError('No forces found in atoms object')

    f = open(filename, 'w')
    f.write('ITEM: TIMSTEP\n0\n')
    f.write('ITEM: NUMBER OF ATOMS\n%d\n' % len(atoms))
    f.write('ITEM: BOX BOUNDS pp pp pp\n')
    f.write('0.0  {:16.11f}\n'.format(atoms.cell[0][0]))
    f.write('0.0  {:16.11f}\n'.format(atoms.cell[1][1]))
    f.write('0.0  {:16.11f}\n'.format(atoms.cell[2][2]))

    f.write('ITEM: ATOMS id type xu yu zu dx dy dz fx fy fz\n')
    for k, (num, pos, disp, force) in enumerate(zip(numbers,
                                                    positions,
                                                    displacements,
                                                    forces), start=1):
        f.write('{:5d}  {:5d}'.format(k, num))
        f.write((' ' + 3*' {:16.11f}').format(*pos))
        f.write((' ' + 3*' {:16.11f}').format(*disp))
        f.write((' ' + 3*' {:16.11f}').format(*force))
        f.write('\n')

    f.close()
