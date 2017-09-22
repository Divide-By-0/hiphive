from string import ascii_lowercase, ascii_uppercase

import numpy as np
import spglib as spg

from ase import Atoms as aseAtoms
from .atom import Atom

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

#def get_prim(prototype_structure, symprec):
#    spg_cell = (prototype_structure.cell,
#                prototype_structure.get_scaled_positions(),
#                prototype_structure.numbers)
#    if symprec is None:
#        prim = spg.standardize_cell(spg_cell, to_primitive=True)
#    else:
#        prim = spg.standardize_cell(spg_cell, to_primitive=True, symprec=symprec)
#    prim = Atoms(cell=prim[0], scaled_positions=prim[1].round(8)%1, numbers=prim[2], pbc=True)
#    return Atoms(prim)

def symmetrize_fc(fc, tol=1e-10):
    """ Makes a symbolic symmetrization of a fc """

    fc_int = np.round(fc/tol).astype(int)

    fc_chars = np.empty(fc_int.shape, dtype=object).flatten()
    all_chars = ascii_lowercase + ascii_uppercase
    lookup_chars = {}
    for i, val in enumerate(fc_int.flatten()):
        if val == 0:
            fc_chars[i] = 0
        elif val in lookup_chars.keys():
            fc_chars[i] = lookup_chars[val]
        elif -val in lookup_chars.keys():
            fc_chars[i] = '-%s' % lookup_chars[-val]
        else:
            lookup_chars[val] = all_chars[len(lookup_chars.keys())]
            fc_chars[i] = lookup_chars[val]
    return fc_chars.reshape(fc_int.shape)


def align_super_cell(sc, target, symprec=None):

    if symprec is None:
        spg_cell = spg.standardize_cell(sc, to_primitive=True, no_idealize=True)
    else:
        spg_cell = spg.standardize_cell(sc, to_primitive=True, no_idealize=True, symprec=symprec)
    sc_prim = Atoms(cell=spg_cell[0], scaled_positions=spg_cell[1].round(8)%1, numbers=spg_cell[2], pbc=True)
    R = np.dot(target.cell.T, np.linalg.inv(sc_prim.cell.T))
    assert abs(abs(np.linalg.det(R)) - 1) < 0.001 

    sc_spos_0 = sc_prim.basis[0]
    for target_spos in target.basis:
        T = np.subtract(target_spos, sc_spos_0)
        for i, sc_prim_spos in enumerate(sc_prim.basis):
            new_sc_prim_spos = np.add(target_spos, T)
            new_sc_prim_spos = np.round(new_sc_prim_spos, decimals=8) % 1
            for target_spos, target_number in zip(target.basis, target.numbers):
                if (sc_prim.numbers[i] == target_number) and np.linalg.norm(new_sc_prim_spos - target_spos) < 0.001:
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
