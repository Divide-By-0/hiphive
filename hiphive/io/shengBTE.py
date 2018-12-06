"""
The ``io.shengBTE`` module provides functions for reading and writing data
files in shengBTE format.

Todo
----
These functions have not really been tested, i.e. write a fc3 with
write_shengBTE_fc3 and pass the file to shengBTE

"""

import numpy as np
from ase.geometry import find_mic
from ..core.atoms import spos_to_atom
from ..force_constants import get_permuted_fcs


def read_shengBTE_fc3(filename, atoms_prim, atoms_super):
    raise NotImplementedError


def write_shengBTE_fc3(filename, fcs, atoms_prim):
    """Write third order force constants file in shengBTE format.

    Parameters
    -----------
    filename: str
        input file name
    fcs : ForceConstants
        forceconstants must contain atoms object, and it must be a repeated
        from the atoms_prim
    atoms_prim: ASE Atoms object
        primitive configuration (equivalent to ``POSCAR`` file used in the
        shengBTE calculation)
    """

    data_shengBTE = _fcs_to_shengBTE_data(fcs, prim)

    with open(filename, 'w') as f:
        f.write('{}\n\n'.format(len(fc3_dict_sheng)))

        for index, ((i, j, k), fc_ijk) in enumerate(fc3_dict_sheng.items()):

            f.write('{:5d}\n'.format(index + 1))

            f.write((3*'{:14.10f}'+'\n').format(*tuple(cell_positions[j])))
            f.write((3*'{:14.10f}'+'\n').format(*tuple(cell_positions[k])))
            f.write((3*'{:5d}'+'\n').format(basis_indices[i],
                                            basis_indices[j],
                                            basis_indices[k]))

            for x, y, z in product(range(3), range(3), range(3)):
                f.write((3*' {:}').format(x+1, y+1, z+1))
                f.write('    {:14.10f}\n'.format(fc_ijk[x, y, z]))
            f.write('\n')


def _fcs_to_shengBTE_data(fcs, prim, cutoff=np.inf):
    """ Produces a list containing fcs in shengBTE format """

    atoms = fcs.atoms
    indices, offsets = [], []
    for atom in atoms:
        spos = np.linalg.solve(prim.cell.T, atom.position)
        for index, spos_prim in enumerate(prim.get_scaled_positions()):
            offset = spos - spos_prim
            rounded_offset = np.round(offset)
            if not np.allclose(rounded_offset, offset, rtol=0, atol=1e-3):
                continue
            rounded_offset = rounded_offset.astype(np.int64)
            assert np.allclose(rounded_offset, offset)
            indices.append(index)
            offsets.append(rounded_offset)
            break
        else:
            raise Exception('prim not compatible with atoms')
    indices, offsets = np.array(indices), np.array(offsets)

    mic = np.zeros((len(atoms), len(atoms)), dtype=bool)
    for a0 in atoms:
        for a1 in atoms:
            dv = a1.position - a0.position
            tmp = find_mic([dv], atoms.cell)
            dv_mic, dr_mic = tmp[0][0], tmp[1][0]
            mic[a0.index, a1.index] = np.allclose(
                dv, dv_mic) and (dr_mic < cutoff)

    data = {}
    n_atoms = len(atoms)
    for i in range(n_atoms):
        for j in range(n_atoms):
            if not mic[i, j]:
                continue
            for k in range(n_atoms):
                if not (mic[i, k] and mic[j, k]):
                    continue

                i0 = indices[i]
                i1 = indices[j]
                i2 = indices[k]
                o0 = offsets[i]
                o1 = offsets[j] - o0
                o2 = offsets[k] - o0

                key = (i0, i1, i2) + tuple(o1) + tuple(o2)

                if key in data:
                    continue

                data[key] = fcs[i, j, k]

    new_data = []
    for k, fc in data.items():
        if np.linalg.norm(fc) < 1e-8:
            continue
        entry = [k[0] + 1, k[1] + 1, k[2] + 1]
        cell_pos1 = np.dot(k[3:6], prim.cell)
        cell_pos2 = np.dot(k[6:9], prim.cell)
        entry.extend([cell_pos1, cell_pos2])
        entry.append(fc)
        new_data.append(entry)

    return new_data
