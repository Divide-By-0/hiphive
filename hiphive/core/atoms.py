import numpy as np
import numbers
import itertools
from ase import Atoms as aseAtoms
import spglib as spg
from hiphive.io.logging import hiphive_logger
from timeit import default_timer as timer
logger = hiphive_logger.getChild('align_supercell')


class Atom(list):
    '''Unique representation of an atom in a lattice with a basis

    Class for storing information about the position of an atom in a supercell
    relative to the origin of the underlying primitive cell. This class is used
    for handling the relationship between a primitive cell and supercells
    derived thereof.
    '''
    def __init__(self, *args):
        '''Initialize self
        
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
        >>> atom = Atom([1, 0, 0, 3])
        '''
        # If only one argument it must be a list (#3 in examples)
        if len(args) == 1:
            site = args[0][0]
            offset_x = args[0][1]
            offset_y = args[0][2]
            offset_z = args[0][3]
        # If two arguments it must be a site and an offset array (#2)
        elif len(args) == 2:
            site = args[0]
            offset_x = args[1][0]
            offset_y = args[1][1]
            offset_z = args[1][2]
        # If four arguments it must be (#3)
        elif len(args) == 4:
            site = args[0]
            offset_x = args[1]
            offset_y = args[2]
            offset_z = args[3]
        else:
            raise TypeError

        integral_error_text = 'Input must be integral type'
        assert isinstance(site, numbers.Integral), integral_error_text
        assert isinstance(offset_x, numbers.Integral), integral_error_text
        assert isinstance(offset_y, numbers.Integral), integral_error_text
        assert isinstance(offset_z, numbers.Integral), integral_error_text
        super().__init__([site, offset_x, offset_y, offset_z])

    @property
    def site(self):
        '''int : index of corresponding site in the primitive basis'''
        return self[0]

    @property
    def offset(self):
        '''list of floats : translational offset of the supercell site relative
        to the origin of the primitive cell in units of primitive lattice
        vectors'''
        return self[1:]


class Atoms(aseAtoms):
    '''Minimally augmented version of the ASE Atoms class suitable for handling
    primitive cell information.'''
    @property
    def basis(self):
        '''ndarray : scaled coordinates of the sites in the primitive basis'''
        return self.get_scaled_positions()


def atom_to_spos(atom, basis):
    '''Helper function for obtaining the position of a supercell atom in scaled
    coordinates.

    Parameters
    ----------
    atom : HiPhive Atom object
        supercell atom
    basis : list
        positions of sites in the primitive basis

    Returns
    -------
    array : numpy array
        scaled coordinates of an atom in a supercell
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
    tol : float
        A general tolerance

    Returns
    -------
    HiPhive Atom object
        supercell atom
    '''
    for i, base in enumerate(basis):
        offset = np.subtract(spos, base)
        diff = offset - np.round(offset, 0)
        if np.linalg.norm(diff) < tol:
            offset = np.round(offset, 0).astype(int).tolist()
            site = i
            # Just to be sure
            atom = Atom(site, offset)
            assert np.linalg.norm(spos - atom_to_spos(atom, basis)) < tol
            return atom
    s = '{} not compatible with {} and tolerance {}'.format(spos, basis, tol)
    raise Exception(s)


def relate_structures(reference, target, symprec=None):

    # Reference
    logger.debug('Reference cell:\n{}'.format(reference.cell))
    logger.debug('Reference spos:\n{}'.format(reference.get_scaled_positions()))
    logger.debug('Reference numbers:\n{}'.format(reference.numbers))
    ref_prim = spg.standardize_cell(reference, to_primitive=True,
                                    no_idealize=True)
    cell = ref_prim[0]
    basis = ref_prim[1]
    numbers = ref_prim[2]
    logger.debug('Reference primitive cell:\n{}'.format(cell))
    logger.debug('Reference primitive basis:\n{}'.format(basis))
    logger.debug('Reference primitive numbers:\n{}'.format(numbers))
    if np.any(np.isclose(basis, 1)):
        logger.warning('Found reference basis close to 1 when relating structures!' + 
                       'Basis:\n{}'.format(basis))
        basis = basis.round(8) % 1
        logger.warning('Wrapping to:\n{}'.format(basis))
    ref = Atoms(cell=cell, scaled_positions=basis, numbers=numbers, pbc=True)

    # Target
    logger.debug('Target cell:\n{}'.format(target.cell))
    logger.debug('Target spos:\n{}'.format(target.get_scaled_positions()))
    logger.debug('Target numbers:\n{}'.format(target.numbers))
    tar_prim = spg.standardize_cell(target, to_primitive=True,
                                    no_idealize=True)
    cell = tar_prim[0]
    basis = tar_prim[1]
    numbers = tar_prim[2]
    logger.debug('Target primitive cell:\n{}'.format(cell))
    logger.debug('Target primitive basis:\n{}'.format(basis))
    logger.debug('Target primitive numbers:\n{}'.format(numbers))
    if np.any(np.isclose(basis, 1)):
        logger.warning('Found target basis close to 1 when relating structures!' + 
                       'Basis:\n{}'.format(basis))
        basis = basis.round(8) % 1
        logger.warning('Wrapping to:\n{}'.format(basis))
    tar = Atoms(cell=cell, scaled_positions=basis, numbers=numbers, pbc=True)

    I3 = np.eye(3)
    rotations = []
    for perm in itertools.permutations([0,1,2]):
        R = np.dot(tar.cell.T, np.linalg.inv(ref.cell[perm,:].T))
        for perm2 in itertools.product([1,-1], repeat=3):
            R = np.dot(R, np.diag(perm2))
            if np.allclose(np.dot(R, R.T), I3):
                rotations.append(R)
    if len(rotations) == 0:
        raise Exception('Found no rotations! Reference cell:\n{}'+
                        '\nTarget cell:\n{}'.format(ref.cell, tar.cell))

    for R in rotations:
        new_ref_basis = []
        S = np.dot(np.linalg.inv(tar.cell.T), np.dot(R, ref.cell.T))
        for ref_base in ref.basis:
            new_ref_base = np.dot(S, ref_base)
            new_ref_basis.append(new_ref_base)
        for tar_base in tar.basis:
            T = np.subtract(tar_base, new_ref_basis[0])
            for i, new_ref_base in enumerate(new_ref_basis):
                new_translated_ref_base = np.add(ref_base, T)
                new_translated_ref_base = new_translated_ref_base.round(8) % 1
                for tar_base, tar_num in zip(tar.basis, tar.numbers):
                    if (ref.numbers[i] == tar_num and \
                            np.allclose(new_translated_ref_base, tar_base)):
                        break  # Found match!
                else:
                    break  # Found no match
            else:
                break  # Found match for all
        else:
            continue
        break
    else:
        raise Exception('Found no translation')

    return R, T        



def align_super_cell(sc, prim, symprec=None):
    '''Rotate and translate a supercell configuration such that it is aligned
    with the target primitive cell.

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
    tuple of ASE Atoms object, 3x3 numpy array, 3-dimensional vector
        The method returns the aligned supercell configuration as well as the
        rotation matrix and the translation vector that related the input to
        the aligned supercell configuration. The translation vector is in the
        target systems scaled coordinates.
    '''
    
    R, T = relate_structures(sc, target)

    # Create the aligned system
    aligned_sc = Atoms(sc.copy())
    aligned_sc.pbc = False
    aligned_sc.positions = np.dot(R, aligned_sc.positions.T).T
    aligned_sc.cell = target.cell
    aligned_sc.set_scaled_positions(aligned_sc.get_scaled_positions() + T)
    aligned_sc.cell = np.dot(R, sc.cell.T).T
    aligned_sc.pbc = True
    aligned_sc.wrap()

    return aligned_sc, R, T
