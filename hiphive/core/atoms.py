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


class Atom:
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

        self._site = site
        self._offset = offset

    @property
    def site(self):
        """int : index of corresponding site in the primitive basis"""
        return self._site

    @property
    def offset(self):
        """list of ints : translational offset of the supercell site relative
        to the origin of the primitive cell in units of primitive lattice
        vectors"""
        return self._offset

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

    def __hash__(self):
        return hash((self._site, *self.offset))

    def __eq__(self, other):
        if not isinstance(other, Atom):
            return False
        return self.site == other.site and self.offset == other.offset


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
def relate_structures(reference, target, symprec=None):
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
    # TODO: Actually forward the symprec
    # TODO: Should the symprec be fetched from core config?
    # TODO: Make sure the input is what we expect

    # We start by finding the prim structures of the two inputs
    prims = {}
    for struct, name in zip([reference, target], ['reference', 'target']):

        logger.debug(name + ' cell:\n{}'.format(struct.cell))
        logger.debug(name + ' spos:\n{}'.format(struct.get_scaled_positions()))
        logger.debug(name + ' numbers:\n{}'.format(struct.numbers))

        spg_prim = spg.standardize_cell(struct, to_primitive=True,
                                        no_idealize=True)

        cell = spg_prim[0]
        basis = spg_prim[1]
        numbers = spg_prim[2]

        logger.debug(name + ' primitive cell:\n{}'.format(cell))
        logger.debug(name + ' primitive basis:\n{}'.format(basis))
        logger.debug(name + ' primitive numbers:\n{}'.format(numbers))

        # Check so that spglib does not return 0.9999... like basis
        if np.any(np.isclose(basis, 1)):  # TODO: Fix random tol
            logger.debug('Found {} basis close to 1 when '
                         'relating structures! Basis:\n{}'.format(name, basis))
            basis = basis.round(8) % 1  # TODO: Fix random round
            logger.debug('Wrapping to:\n{}'.format(basis))
        prims[name] = Atoms(cell=cell, scaled_positions=basis,
                            numbers=numbers, pbc=True)
    ref = prims['reference']
    tar = prims['target']

    # Assert that the species match
    ref_num = sorted(ref.numbers)
    tar_num = sorted(tar.numbers)
    assert_text = ('Atom species do not match. Ref:{}, Tar:{}'
                   .format(ref_num, tar_num))
    assert ref_num == tar_num, assert_text

    # Assert cell size
    ref_det = np.linalg.det(ref.cell)
    tar_det = np.linalg.det(tar.cell)
    assert_text = ('Cell sizes do not match. Check lattice constants!\n'
                   'Ref: det = {:.3f}, cell = \n{}\n'
                   'Tar: det = {:.3f}, cell = \n{}'
                   .format(ref_det, ref.cell, tar_det, tar.cell))
    assert np.isclose(ref_det, tar_det), assert_text  # TODO: tolerance

    # Test all the permutations of the cell transformation
    logger.debug('Finding rotations...')
    rotations = []
    for perm in itertools.permutations([0, 1, 2]):
        R = np.dot(tar.cell.T, np.linalg.inv(ref.cell[perm, :].T))
        # Make sure the improper rotations are included
        for perm2 in itertools.product([1, -1], repeat=3):
            R = np.dot(R, np.diag(perm2))
            # Make sure the rotation is orthonormal
            if np.allclose(np.dot(R, R.T), np.eye(3)):  # TODO: fix tolerance
                rotations.append(R)
    logger.debug('Found {} rotations'.format(len(rotations)))

    # Remove duplicate rotations
    # TODO: This type of operation is common. Break out into util func?
    rotations_unique = []
    for R in rotations:
        for R_unique in rotations_unique:
            if np.allclose(R, R_unique):
                break
        else:
            rotations_unique.append(R)
    rotations = rotations_unique
    logger.debug('Found {} unique rotations'.format(len(rotations)))

    assert_text = ('Found no rotations! Reference cell:\n{}'
                   '\nTarget cell:\n{}'.format(ref.cell, tar.cell))
    assert rotations, assert_text

    logger.debug('Finding translations...')
    # Test all possible translations between the two basis sets
    # TODO: Fix this mess
    for R in rotations:
        # This is the rotation matrix in scaled coordinates
        S = np.dot(np.linalg.inv(tar.cell.T), np.dot(R, ref.cell.T))
        # Rotate the ref basis with the rotation
        new_ref_basis = [np.dot(S, ref_base) for ref_base in ref.basis]
        # Try all the translations by using the diff from the first atom
        for tar_base in tar.basis:
            # This will map atom 0 in the ref base onto tar_base in the
            # target basis
            T = np.subtract(tar_base, new_ref_basis[0])
            # Translate the reference basis
            for i, new_ref_base in enumerate(new_ref_basis):
                new_translated_ref_base = np.add(new_ref_base, T)
                # Eventually wrap into the cell again
                # TODO: Fix random round
                new_translated_ref_base = new_translated_ref_base.round(8) % 1
                # Check that they match
                for tar_base, tar_num in zip(tar.basis, tar.numbers):
                    if (ref.numbers[i] == tar_num and
                            np.allclose(new_translated_ref_base, tar_base)):
                        # Found match! Now try the next ref site
                        break
                else:
                    # Found no match. This can not be the correct translation
                    break
                # Pass here and try the next ref site
            else:
                # Found match for all ref atoms!
                break
            # Pass here and try another translations
        else:
            # Try the next rotation
            continue
        # We came here because all atoms had a match
        break
    else:
        raise Exception('Found no translation! Ref basis:\n{}\nTar basis:\n{}'
                        .format(ref.basis, tar.basis))

    # Transform the translations to cart coordinates
    T = np.dot(T, tar.cell)

    logger.debug('Found rotation\n{}\nand translation\n{}'.format(R, T))

    return R, T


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
