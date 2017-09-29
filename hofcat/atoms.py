import numpy as np
import numbers
from ase import Atoms as aseAtoms
import spglib as spg


class Atom(list):
    """
    Atom struct

    An atom struct object collects the information about the position of an
    atom in site/offset form. I.e. [site, offset_x, offset_y, offset_z]. This
    is relative to some primitive cell object.

    Checks that input is integers. Have no reference to e.g. AtomList.

    Example::

        atom = Atom(1, 0, 0, 3)
        atom = Atom(1, [0,0,3])

    """
    def __init__(self, *args):
        if len(args) == 2:
            site = args[0]
            offset_x = args[1][0]
            offset_y = args[1][1]
            offset_z = args[1][2]
        elif len(args) == 4:
            site = args[0]
            offset_x = args[1]
            offset_y = args[2]
            offset_z = args[3]
        else:
            raise TypeError

        integral_error_text = 'site must be integral type'
        assert isinstance(site, numbers.Integral), integral_error_text
        assert isinstance(offset_x, numbers.Integral), integral_error_text
        assert isinstance(offset_y, numbers.Integral), integral_error_text
        assert isinstance(offset_z, numbers.Integral), integral_error_text
        super().__init__([site, offset_x, offset_y, offset_z])

    @property
    def site(self):
        return self[0]

    @property
    def offset(self):
        return self[1:]


class Atoms(aseAtoms):
    @property
    def basis(self):
        return self.get_scaled_positions()


def atom_to_spos(atom, basis):
    return np.add(atom.offset, basis[atom.site])


def spos_to_atom(spos, basis, tol=1e-4):
    for i, base in enumerate(basis):
        offset = np.subtract(spos, base)
        diff = offset - np.round(offset, 0)
        if np.linalg.norm(diff) < tol:
            offset = np.round(offset, 0).astype(int).tolist()
            site = i
            assert np.linalg.norm(spos - np.add(offset, basis[site])) < tol
            return Atom(site, offset)
    assert False, spos


def align_super_cell(sc, target, symprec=None):

    if symprec is None:
        spg_cell = spg.standardize_cell(sc, to_primitive=True,
                                        no_idealize=True)
    else:
        spg_cell = spg.standardize_cell(sc, to_primitive=True,
                                        no_idealize=True, symprec=symprec)
    sc_prim = Atoms(cell=spg_cell[0],
                    scaled_positions=spg_cell[1].round(8) % 1,
                    numbers=spg_cell[2], pbc=True)
    R = np.dot(target.cell.T, np.linalg.inv(sc_prim.cell.T))
    assert abs(abs(np.linalg.det(R)) - 1) < 0.001
    sc_spos_0 = sc_prim.basis[0]
    for target_spos in target.basis:
        T = np.subtract(target_spos, sc_spos_0)
        for i, sc_prim_spos in enumerate(sc_prim.basis):
            new_sc_prim_spos = np.add(target_spos, T)
            new_sc_prim_spos = np.round(new_sc_prim_spos, decimals=8) % 1
            for target_spos, target_number in zip(target.basis,
                                                  target.numbers):
                if (sc_prim.numbers[i] == target_number) and \
                        np.linalg.norm(new_sc_prim_spos - target_spos) < 0.001:
                    break
            else:
                break
        else:
            break
    else:
        raise Exception('Found no translation')
    aligned_sc = Atoms(sc.copy())
    aligned_sc.pbc = False
    aligned_sc.positions = np.dot(R, aligned_sc.positions.T).T
    aligned_sc.cell = target.cell
    aligned_sc.set_scaled_positions(aligned_sc.get_scaled_positions() + T)
    aligned_sc.cell = np.dot(R, sc.cell.T).T
    aligned_sc.pbc = True
    aligned_sc.wrap()

    return aligned_sc, R, T
