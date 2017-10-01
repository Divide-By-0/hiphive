'''
The ``io.lammps`` module provides functions for reading and writing data files
in lammps dump format.
'''


import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from ase.geometry import find_mic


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


def write_lammps_dump_with_disp_forces(atoms, filename, ideal_positions):
    """ Write atomic configuration to output file in lammps format.

    This method calls ``atoms.get_forces()`` to obtain the atomic forces. In
    addition to the standard fields the output file will contain the atomic
    forces and displacements.

    Parameters
    ----------
    atoms : ASE Atoms object
        input configuration
    filename : str
        name of output file
    ideal_positions : list of 3-dimensional vectors
        ideal atomic positions (used for calculating atomic displacements)

    Todo
    ----
    At present only cubic cells are supported and periodic boundary conditions
    are assumed to apply. Also the method writes only single snapshots.
    """

    # Only cubic cells allowed :(
    if abs(np.prod(np.diag(atoms.cell)) - atoms.get_volume()) > 1e-3:
        raise RuntimeError('Cell not cubic, please rewrite this function')

    positions = atoms.positions
    forces = atoms.get_forces()
    symbols = atoms.get_chemical_symbols()
    atom_types = sorted(set(symbols))

    displacements = []
    for pos, ideal_pos in zip(atoms.positions, ideal_positions):
        v_ij = np.array([pos - ideal_pos])
        displacements.append(find_mic(v_ij, atoms.cell, pbc=True)[0][0])
    displacements = np.array(displacements)

    positions = ideal_positions

    f = open(filename, 'w')
    f.write('ITEM: TIMSTEP\n0\n')
    f.write('ITEM: NUMBER OF ATOMS\n%d\n' % len(atoms))
    f.write('ITEM: BOX BOUNDS pp pp pp\n')
    f.write('0.0  {:16.11f}\n'.format(atoms.cell[0][0]))
    f.write('0.0  {:16.11f}\n'.format(atoms.cell[1][1]))
    f.write('0.0  {:16.11f}\n'.format(atoms.cell[2][2]))

    f.write('ITEM: ATOMS id type xu yu zu dx dy dz fx fy fz\n')
    for k, (sym, pos, disp, force) in enumerate(zip(symbols,
                                                    positions,
                                                    displacements,
                                                    forces), start=1):
        f.write('{:5d}  {:5d}'.format(k, atom_types.index(sym) + 1))
        f.write((' ' + 3*' {:16.11f}').format(*pos))
        f.write((' ' + 3*' {:16.11f}').format(*disp))
        f.write((' ' + 3*' {:16.11f}').format(*force))
        f.write('\n')

    f.close()
