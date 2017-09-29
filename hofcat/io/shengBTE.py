"""
ShengBTE format

 3276

    1
0.0000000000e+00 0.0000000000e+00 0.0000000000e+00
0.0000000000e+00 0.0000000000e+00 0.0000000000e+00
     1      1      1
 1  1  1     0.0000000000e+00
 1  1  2    -1.9120484189e+01
 1  1  3     0.0000000000e+00
 1  2  1    -1.9120484189e+01
 1  2  2     0.0000000000e+00
 1  2  3     0.0000000000e+00
 1  3  1     0.0000000000e+00
 1  3  2     0.0000000000e+00
 1  3  3     0.0000000000e+00
 2  1  1    -1.9120484189e+01
 2  1  2     0.0000000000e+00
 2  1  3     0.0000000000e+00
 2  2  1     0.0000000000e+00
 2  2  2     1.9120479820e+01
 2  2  3     0.0000000000e+00
 2  3  1     0.0000000000e+00
 2  3  2     0.0000000000e+00
 2  3  3     0.0000000000e+00
 3  1  1     0.0000000000e+00
 3  1  2     0.0000000000e+00
 3  1  3     0.0000000000e+00
 3  2  1     0.0000000000e+00
 3  2  2     0.0000000000e+00
 3  2  3     0.0000000000e+00
 3  3  1     0.0000000000e+00
 3  3  2     0.0000000000e+00
 3  3  3     0.0000000000e+00

 """

import numpy as np
from ase.geometry import wrap_positions
from hofcat.utility.geometry import find_pos_in_array


def read_shengBTE_fc3(fc3_file, atoms_prim, atoms_super):
    """ Reads shengBTE third order force constant file

    Parameters
    -----------
    fc_file: str
        force constant file
    atoms_prim: ase-atoms
        atoms object for the primitive POSCAR used in calculation
    atoms_super: ase-atoms
        atoms object for the supercell SPOSCAR used in calculation

    Returns
    --------
    fc3_dict: dict
        dictionary with keys corresponding to triplets in atoms_super and
        values corresponding to their force constant as a np.array((3,3,3))
    """

    basis = atoms_prim.positions.copy()

    fc3_dict = {}
    with open(fc3_file) as f:

        lines = f.readlines()
        num_fcs = int(lines[0])
        line_index = 2
        for i in range(1, num_fcs+1):

            # sanity check
            assert int(lines[line_index]) == i, (int(lines[line_index]), i)

            # find atomic indices in supercell for the three atoms
            cell_pos0 = np.array([0.0, 0.0, 0.0])
            cell_pos1 = np.array([float(fld) for fld in lines[line_index+1].split()])
            cell_pos2 = np.array([float(fld) for fld in lines[line_index+2].split()])

            basis_index0, basis_index1, basis_index2 = [int(fld)-1 for fld in lines[line_index+3].split()]

            spos0 = cell_pos0 + basis[basis_index0]
            spos1 = cell_pos1 + basis[basis_index1]
            spos2 = cell_pos2 + basis[basis_index2]

            spos0, spos1, spos2 = wrap_positions([spos0, spos1, spos2], atoms_super.cell, pbc=True)

            ind0 = find_pos_in_array(spos0, atoms_super.positions)
            ind1 = find_pos_in_array(spos1, atoms_super.positions)
            ind2 = find_pos_in_array(spos2, atoms_super.positions)

            # parse fc_ijk
            fc3_ijk = np.zeros((3, 3, 3))
            for n in range(27):
                x, y, z = [int(fld)-1 for fld in lines[line_index+4+n].split()[:3]]
                fc3_ijk[x, y, z] = float(lines[line_index+4+n].split()[-1])
            fc3_dict[(ind0, ind1, ind2)] = fc3_ijk

            line_index += 32

    return fc3_dict


def write_shengBTE_fc3(fc_file, atoms, fc3_dict):
    print('Implement me')
