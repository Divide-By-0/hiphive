import numpy as np
import numbers
from ase import Atoms as aseAtoms
import spglib as spg


class Atom(list):
    """
    Class for storing information about the position of an atom in a supercell
    relative to the origin of the underlying primitive cell. This class is used
    for handling the relationship between a primitive cell and supercells
    derived thereof.

    An :class:`Atom` object can be initialized by providing either

    * a list with four elements, which is interpreted as
      [`site`, `offset_x`, `offset_y`, `offset_z`], or
    * a list with two elements, which is interpreted as
      [`site`, [`offset_x`, `offset_y`, `offset_z`]].

    where all of the elements are integers. Here, `site` indicates the index of
    a site in the primitive basis and `offset` describes the translation of the
    atom position in the supercell relative to the origin in units of the
    primitive cell vectors.

    Examples
    --------
    The two following commands yield identical results

    >>> atom = Atom(1, 0, 0, 3)
    >>> atom = Atom(1, [0, 0, 3])

    Todo
    ----
    Check that docstring description is correct.
    """
    def __init__(self, *args):
        if len(args) == 1:
            site = args[0][0]
            offset_x = args[0][1]
            offset_y = args[0][2]
            offset_z = args[0][3]
        elif len(args) == 2:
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
        '''Index of corresponding site in the primitive basis.'''
        return self[0]

    @property
    def offset(self):
        '''Translational offset of the supercell site relative to the origin of
        the primitive cell in units of primitive lattice vectors.'''
        return self[1:]


class Atoms(aseAtoms):
    '''Minimally augmented version of the ASE Atoms class suitable for handling
    primitive cell information.'''
    @property
    def basis(self):
        '''Scaled coordinates of the sites in the primitive basis.'''
        return self.get_scaled_positions()


def atom_to_spos(atom, basis):
    '''Helper function for obtaining the position of a supercell atom in scaled
    coordinates.

    Parameters
    ----------
    atom : :class:`Atom` object
        supercell atom
    basis : list
        positions of sites in the primitive basis

    Returns
    -------
    list
        scaled coordinates of an atom in a supercell

    Todo
    ----
    Check that docstring description is correct.
    '''
    return np.add(atom.offset, basis[atom.site])


def spos_to_atom(spos, basis, tol=1e-4):
    '''Helper function for transforming a supercell position to the primitive
    basis.

    Parameters
    ----------
    spos : list
        scaled coordinates of an atom in a supercell
    basis : list
        positions of sites in the primitive basis

    Returns
    -------
    :class:`Atom` object
        supercell atom

    Todo
    ----
    Check that docstring description is correct.
    '''
    for i, base in enumerate(basis):
        offset = np.subtract(spos, base)
        diff = offset - np.round(offset, 0)
        if np.linalg.norm(diff) < tol:
            offset = np.round(offset, 0).astype(int).tolist()
            site = i
            # Just to be sure
            assert np.linalg.norm(spos - np.add(offset, basis[site])) < tol
            return Atom(site, offset)
    raise Exception('{} not compatible with {} and tolerance {}'.format(spos, basis, tol))


def align_super_cell(sc, target, symprec=None):
    '''
    Rotate and translate a supercell configuration such that it is aligned with
    the target primitive cell.

    Parameters
    ----------
    sc : ASE Atoms object
        supercell configuration
    target : hiphive Atoms object
        target primitive configuration
    symprec : float
        precision parameter forwarded to spglib

    Returns
    -------
    ASE Atoms object, 3x3 numpy array, 3-dimensional vector
        The method returns the aligned supercell configuration as well as the
        rotation matrix and the translation vector that related the input to
        the aligned supercell configuration. The translation vector is in the
        target systems scaled coordinates.
    Todo
    ----
    Check that docstring description is correct.
    '''

    sc = Atoms(sc)
    target = Atoms(target)

    sc_std = spg.standardize_cell(sc, to_primitive=False, no_idealize=True)
    P_sc = spg.get_symmetry_dataset(sc_std)['transformation_matrix']
    P_sc_cart = np.dot(np.dot(sc_std[0].T,P_sc),np.linalg.inv(sc_std[0].T))
    assert abs(abs(np.linalg.det(P_sc_cart)) - 1) < 0.001

    target_std = spg.standardize_cell(target, to_primitive=False, no_idealize=True)
    P_target = spg.get_symmetry_dataset(target_std)['transformation_matrix']
    P_target_cart = np.dot(np.dot(target_std[0].T,P_target),np.linalg.inv(target_std[0].T))
    assert abs(abs(np.linalg.det(P_target_cart)) - 1) < 0.001

    R = np.dot(P_sc_cart,np.linalg.inv(P_target_cart))

    assert abs(abs(np.linalg.det(R)) - 1) < 0.001


    spg_cell = spg.standardize_cell(sc, to_primitive=True, no_idealize=True)
    
    sc_prim = Atoms(cell=spg_cell[0],
                    scaled_positions=spg_cell[1].round(8) % 1,
                    numbers=spg_cell[2], pbc=True)

    sc_spos_0 = sc_prim.basis[0]
    print('Target:', flush=True)
    print(target.basis, flush=True)
    print(target.numbers, flush=True)
    print('sc_prim', flush=True)
    print(sc_prim.basis, flush=True)
    print(sc_prim.numbers, flush=True)
    for target_spos in target.basis:
        T = np.subtract(target_spos, sc_spos_0)
        for i, sc_prim_spos in enumerate(sc_prim.basis):
            new_sc_prim_spos = np.add(sc_prim_spos, T)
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
