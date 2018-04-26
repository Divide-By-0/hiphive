import itertools
import numpy as np
import spglib as spg
from . import atoms as atoms_module
from ..io.logging import logger

logger = logger.getChild('relate_structures')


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
        raise Exception('Found no translation! Reference basis:'
                        '\n{}\nTarget basis:\n{}'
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
    """ Asserts that two configurations contain the same number and types of
    atoms. """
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
    prim = atoms_module.Atoms(cell=spg_prim[0],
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
    return atoms_module.Atoms(cell=cell, positions=positions,
                              numbers=atoms.numbers, pbc=atoms.pbc)


def find_translation(ref, tar):
    """Given two compatible atoms returns the translation

    I.e. the two atoms obj must describe the same structure when infinitely
    repeated but differ by a translation
    """

    ref_pos = ref.positions
    ref_numbers = ref.numbers
    # This is the critical bit!
    tar_cell = tar.cell

    ref = atoms_module.Atoms(cell=tar_cell, positions=ref_pos,
                             numbers=ref_numbers, pbc=True)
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
    """Compares two configurations with periodic boundary conditions.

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
    s3 = atoms_module.Atoms(cell=new_cell, positions=pos, numbers=num,
                            pbc=True)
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
