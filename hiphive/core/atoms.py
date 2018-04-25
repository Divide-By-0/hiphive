"""
Collection of functions and classes for handling information concerning atoms
and structures, including the relationship between primitive cell and
supercells that are derived thereof.
"""

import numbers
import itertools
import pickle
import spglib as spg
from ase import Atoms as aseAtoms
import numpy as np

from ..io.logging import logger

# TODO: Rename logger
logger = logger.getChild('align_supercell')


class Atom(list):
    # TODO: This class should inherit some immutable to make it clear that
    # there is no reference to any other obj
    """Unique representation of an atom in a lattice with a basis

    Class for storing information about the position of an atom in a supercell
    relative to the origin of the underlying primitive cell. This class is used
    for handling the relationship between a primitive cell and supercells
    derived thereof.
    Initialize self

    Parameters
    ----------
    site/offset:
        An Atom object can be initialized by providing either

        * four elements, which are interpreted as
          `site`, `offset_x`, `offset_y`, `offset_z`
        * a list with four elements, which is interpreted as
          [`site`, `offset_x`, `offset_y`, `offset_z`], or
        * a list with two elements, which is interpreted as
          [`site`, [`offset_x`, `offset_y`, `offset_z`]].

        where all of the elements are integers. Here, `site` indicates the
        index of a site in the primitive basis and `offset` describes the
        translation of the atom position in the supercell relative to the
        origin in units of the primitive cell vectors.

    Examples
    --------
    The three following commands yield identical results

    >>> atom = Atom(1, 0, 0, 3)
    >>> atom = Atom(1, [0, 0, 3])
    >>> atom = Atom([1, 0, 0, 3])
    """
    def __init__(self, *args):
        # TODO: Decide how to docstring classes!
        # TODO: Explicit init rather than implicit init.
        # If only one argument it must be a list (#3 in examples)
        if len(args) == 1:
            site = args[0][0]
            offset = tuple(args[0][1:])
        # If two arguments it must be a site and an offset array (#2)
        elif len(args) == 2:
            site = args[0]
            offset = tuple(args[1])
        # If four arguments it must be (#3)
        elif len(args) == 4:
            site = args[0]
            offset = tuple(args[1:])
        else:
            raise TypeError

        assert isinstance(site, numbers.Integral)
        assert all(isinstance(i, numbers.Integral) for i in offset)
        assert len(offset) == 3
        assert site >= 0

        super().__init__((site, *offset))

    @property
    def site(self):
        """int : index of corresponding site in the primitive basis"""
        return self[0]

    @property
    def offset(self):
        """list of ints : translational offset of the supercell site relative
        to the origin of the primitive cell in units of primitive lattice
        vectors"""
        return tuple(self[1:])

    def __repr__(self):
        return 'Atom({}, {})'.format(self.site, self.offset)

    def spos(atom, basis):
        return np.add(basis[atom.site], atom.offset)

    def pos(atom, basis, cell):
        spos = atom.spos(basis)
        return np.dot(spos, cell)

    @staticmethod
    def spos_to_atom(spos, basis, tol=None):
        if not tol:
            # TODO: Link to config file
            tol = 1e-4
        for site, base in enumerate(basis):
            offset = np.subtract(spos, base)
            diff = offset - np.round(offset, 0)
            if np.linalg.norm(diff) < tol:
                offset = np.round(offset, 0).astype(int)
                atom = Atom(site, offset)
                assert np.linalg.norm(spos - atom.spos(basis)) < tol, (
                    '{} with basis {} != {}'.format(atom, basis, spos))
                return atom

        s = '{} not compatible with {} and tolerance {}'
        raise Exception(s.format(spos, basis, tol))


class Atoms(aseAtoms):
    """Minimally augmented version of the ASE Atoms class suitable for handling
    primitive cell information.

    Saves and loads by pickle.

    """
    @property
    def basis(self):
        """NumPy array : scaled coordinates of the sites in the primitive basis
        """
        return self.get_scaled_positions()

    def write(self, f):
        """ Write the object to file.

        Note: Only the cell, basis and numbers are stored!

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to write to (file object)
        """
        data = {}
        data['cell'] = self.cell
        data['basis'] = self.basis
        data['numbers'] = self.numbers
        if isinstance(f, str):
            pickle.dump(data, open(f, 'wb'))
        else:
            try:
                pickle.dump(data, f)
            except Exception:
                raise Exception('Failed writing to file.')

    @staticmethod
    def read(f):
        """ Load an hiPhive Atoms object from file.

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to load from (file object)

        Returns
        -------
        hiPhive Atoms object
        """
        if isinstance(f, str):
            data = pickle.load(open(f, 'rb'))
        else:
            try:
                data = pickle.load(f)
            except Exception:
                raise Exception('Failed loading from file.')
        atoms = aseAtoms(numbers=data['numbers'],
                         scaled_positions=data['basis'],
                         cell=data['cell'],
                         pbc=True)
        return Atoms(atoms)


def atom_to_spos(atom, basis):
    """Helper function for obtaining the position of a supercell atom in scaled
    coordinates.

    Parameters
    ----------
    atom : hiPhive Atom object
        supercell atom
    basis : list
        positions of sites in the primitive basis

    Returns
    -------
    array : NumPy array
        scaled coordinates of an atom in a supercell
    """
    return np.add(atom.offset, basis[atom.site])


def spos_to_atom(spos, basis, tol=1e-4):
    """Helper function for transforming a supercell position to the primitive
    basis.

    Parameters
    ----------
    spos : list
        scaled coordinates of an atom in a supercell
    basis : list
        positions of sites in the primitive basis
    tol : float
        a general tolerance

    Returns
    -------
    hiPhive Atom object
         supercell atom
    """
    # TODO: Fix tolerance
    # Loop over all sites in the basis
    for site, base in enumerate(basis):
        # If the scaled position belongs to this site, the offset is the
        # difference in scaled coordinates and should be integer
        offset = np.subtract(spos, base)
        # The diff is the difference between the offset vector and the nearest
        # integer vector.
        diff = offset - np.round(offset, 0)
        # It should be close to the null vector if this is the correct site.
        if np.linalg.norm(diff) < tol:
            # If the difference is less than the tol make the offset integers
            offset = np.round(offset, 0).astype(int)
            # This should be the correct atom
            atom = Atom(site, offset)
            # Just to be sure we check that the atom actually produces the
            # input spos given the input basis
            s = ('Atom=[{},{}] with basis {} != {}'
                 .format(atom.site, atom.offset, basis, spos))
            assert np.linalg.norm(spos - atom_to_spos(atom, basis)) < tol, s
            return atom
    # If no atom was found we throw an error
    s = '{} not compatible with {} and tolerance {}'.format(spos, basis, tol)
    # TODO: Should we throw more explicit error?
    raise Exception(s)


# TODO: This large function maybe deserve its own module?
def relate_structures(ref, tar):
    """Finds rotation and translation operations that align two structures with
    periodic boundary conditions.

    The rotation and translation in Cartesian coordinates will map the
    reference structure onto the target

    Parameters
    ----------
    reference : ASE Atoms
        The reference structure to be mapped
    target : ASE Atoms
        The target structure
    symprec: Float
        Forwarded to spglib

    Returns
    -------
    R : NumPy (3, 3) array
        The rotation matrix in Cartesian coordinates
    T : NumPy (3) array
        The translation vector in Cartesian coordinates
    """

    logger.debug('Reference atoms:')
    debug_log_atoms(ref)
    ref_prim = get_prim(ref)
    logger.debug('Reference prim')
    debug_log_atoms(ref_prim)

    logger.debug('Target atoms:')
    debug_log_atoms(tar)
    tar_prim = get_prim(tar)
    logger.debug('Target prim')
    debug_log_atoms(tar_prim)

    logger.debug('Asserting...')
    assert_numbers(ref_prim, tar_prim)
    assert_volume(ref_prim, tar_prim)

    logger.debug('Finding rotations...')
    rotations = find_rotations(ref_prim.cell, tar_prim.cell)

    logger.debug('Finding transformations...')
    for R in rotations:
        rotated_ref_prim = rotate_atoms(ref_prim, R)
        T = find_translation(rotated_ref_prim, tar_prim)
        if T is not None:
            break
    else:
        raise Exception('Found no translation! Ref basis:\n{}\nTar basis:\n{}'
                        .format(ref_prim.basis, tar_prim.basis))

    logger.debug('Found rotation\n{}\nand translation\n{}'.format(R, T))

    return R, T


def find_rotations(ref_cell, tar_cell):
    """Generate all proper and improper rotations taking ref to tar"""
    # Test all the permutations of the cell transformation
    rotations = []
    for perm in itertools.permutations([0, 1, 2]):
        R = np.dot(tar_cell.T, np.linalg.inv(ref_cell[perm, :].T))
        # Make sure the improper rotations are included
        for inv in itertools.product([1, -1], repeat=3):
            R = np.dot(R, np.diag(inv))
            # Make sure the rotation is orthonormal
            if np.allclose(np.dot(R, R.T), np.eye(3)):  # TODO: tolerance
                for R_tmp in rotations:
                    if np.allclose(R, R_tmp):
                        break
                else:
                    rotations.append(R)
    logger.debug('Found {} rotations'.format(len(rotations)))
    assert_text = ('Found no rotations! Reference cell:\n{}'
                   '\nTarget cell:\n{}'.format(ref_cell, tar_cell))
    assert rotations, assert_text
    return rotations


def assert_numbers(ref, tar):
    """assert two atoms contains the same number and types of atoms"""
    ref_num = sorted(ref.numbers)
    tar_num = sorted(tar.numbers)
    assert_text = ('Atom species do not match. Ref:{}, Tar:{}'
                   .format(ref_num, tar_num))
    assert ref_num == tar_num, assert_text


def assert_volume(ref, tar):
    """Assert cell sizes are equal"""
    ref_det = np.linalg.det(ref.cell)
    tar_det = np.linalg.det(tar.cell)
    assert_text = ('Cell sizes do not match. Check lattice constants!\n'
                   'Ref: det = {:.3f}, prim cell = \n{}\n'
                   'Tar: det = {:.3f}, prim cell = \n{}'
                   .format(ref_det, ref.cell, tar_det, tar.cell))
    assert np.isclose(ref_det, tar_det), assert_text  # TODO: tolerance


def get_prim(atoms):
    """Get prim atoms obj from spglib"""
    spg_prim = spg.standardize_cell(atoms, to_primitive=True,
                                    no_idealize=True)
    prim = Atoms(cell=spg_prim[0],
                 scaled_positions=spg_prim[1],
                 numbers=spg_prim[2],
                 pbc=True)
    return prim


def debug_log_atoms(atoms):
    logger.debug('cell:\n{}'.format(atoms.cell))
    logger.debug('spos:\n{}'.format(atoms.get_scaled_positions()))
    logger.debug('pos:\n{}'.format(atoms.positions))
    logger.debug('numbers:\n{}'.format(atoms.numbers))


def rotate_atoms(atoms, rotation):
    """Rotates the cell and positions of Atoms and returns copy"""
    cell = np.dot(rotation, atoms.cell.T).T
    positions = np.dot(rotation, atoms.positions.T).T
    return Atoms(cell=cell, positions=positions, numbers=atoms.numbers,
                 pbc=atoms.pbc)


def find_translation(ref, tar):
    """Given two compatible atoms returns the translation

    I.e. the two atoms obj must describe the same structure when infinitely
    repeated but differ by a translation
    """

    ref_pos = ref.positions
    ref_numbers = ref.numbers
    # This is the critical bit!
    tar_cell = tar.cell

    ref = Atoms(cell=tar_cell, positions=ref_pos, numbers=ref_numbers,
                pbc=True)
    ref.wrap()

    ref_atom_0 = ref[0]
    for atom in tar:
        if ref_atom_0.symbol != atom.symbol:
            continue
        T = atom.position - ref_atom_0.position
        ref_copy = ref.copy()
        ref_copy.positions += T
        if structures_equal(ref_copy, tar):
            return T
    return None


def structures_equal(s1, s2, tol=1e-4):
    """Compares two pbc atoms structures

    The atoms should have the same
    * cell
    * elements
    * scaled positions (mod 1)
    * pbc

    Compared to Atoms.__eq__ the order of the atoms does not matter
    """
    nAtoms = len(s1)
    if not (np.allclose(s1.cell, s2.cell, atol=tol) and
            nAtoms == len(s2) and
            sorted(s1.numbers) == sorted(s2.numbers) and
            all(s1.pbc == s2.pbc)):
        return False
    new_cell = (s1.cell + s2.cell) / 2
    pos = [a.position for a in s1] + [a.position for a in s2]
    num = [a.number for a in s1] + [a.number for a in s2]
    s3 = Atoms(cell=new_cell, positions=pos, numbers=num, pbc=True)
    for i in range(nAtoms):
        for j in range(nAtoms, len(s3)):
            d = s3.get_distance(i, j, mic=True)
            if abs(d) < tol:
                if s3[i].number != s3[j].number:
                    return False
                break
        else:
            return False
    return True


def align_super_cell(sc, prim, symprec=None):
    """Rotate and translate a supercell configuration such that it is aligned
    with the target primitive cell.

    Parameters
    ----------
    sc : ASE Atoms object
        supercell configuration
    prim : ASE Atoms object
        target primitive configuration
    symprec : float
        precision parameter forwarded to spglib

    Returns
    -------
    tuple of ASE Atoms object, NumPy (3,3) array, 3-dimensional vector
        The method returns the aligned supercell configuration as well as the
        rotation matrix and the translation vector that related the input to
        the aligned supercell configuration.
    """

    # TODO: Make sure the input is what we expect

    R, T = relate_structures(sc, prim)

    # Create the aligned system
    aligned_sc = Atoms(sc.copy())
    aligned_sc.pbc = False
    aligned_sc.positions = np.dot(R, aligned_sc.positions.T).T + T
    aligned_sc.cell = np.dot(R, sc.cell.T).T
    aligned_sc.pbc = True
    aligned_sc.wrap()

    return aligned_sc, R, T
