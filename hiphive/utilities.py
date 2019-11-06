"""
This module contains various support/utility functions.
"""

from typing import List
import numpy as np
import itertools

from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.geometry import find_mic
from ase.geometry import get_distances
from hiphive import ClusterSpace, ForceConstants
from hiphive.force_constant_model import ForceConstantModel
from .io.logging import logger


logger = logger.getChild('utilities')


def get_displacements(atoms: Atoms, atoms_ideal: Atoms, cell_tol=1e-4) -> np.ndarray:
    """Returns the the smallest possible displacements between a
    displaced configuration relative to an ideal (reference)
    configuration.

    Notes
    -----
    * uses :func:`ase.geometry.find_mic`
    * assumes periodic boundary conditions in all directions

    Parameters
    ----------
    atoms
        configuration with displaced atoms
    atoms_ideal
        ideal configuration relative to which displacements are computed
    cell_tol
        cell tolerance, if cell missmatch more than tol value error is raised
    """
    if not np.array_equal(atoms.numbers, atoms_ideal.numbers):
        raise ValueError('Atomic numbers do not match.')
    if np.linalg.norm(atoms.cell - atoms_ideal.cell) > cell_tol:
        raise ValueError('Cells do not match.')

    raw_position_diff = atoms.positions - atoms_ideal.positions
    wrapped_mic_displacements = find_mic(raw_position_diff, atoms_ideal.cell, pbc=True)[0]
    return wrapped_mic_displacements


def prepare_structures(structures: List[Atoms], atoms_ideal: Atoms,
                       calc: Calculator=None) -> None:
    """Prepares a set of structures in the format suitable for a
    :class:`StructureContainer <hiphive.StructureContainer>`.  This
    includes retrieving the forces using the provided calculator,
    resetting the positions to the ideal configuration, and adding
    arrays with forces and displacements.

    Notes
    -----
    Changes the structures in place.

    Parameters
    ----------
    structures
        list of input configurations
    atoms_ideal
        reference configuration relative to which displacements
        are computed
    calc
        ASE calculator used for computing forces
    """
    for atoms_index, atoms in enumerate(structures):

        perm = find_permutation(atoms, atoms_ideal)

        if sorted(perm) != list(perm):
            logger.warning('Detected permuted structure at index {}'.format(atoms_index))

        forces_from_array = atoms.arrays['forces'][perm] if 'forces' in atoms.arrays else None

        # this must be done before position reset
        forces_from_single_point_calculator = atoms.get_forces()[perm] if atoms.calc else None
        
        displacements_from_array = atoms.arrays['displacements'][perm] if 'displacements' in atoms.arrays else None

        atoms = atoms[perm]
        structures[atoms_index] = atoms

        # if the atoms object already has a displacement array check that the
        # positions and displacements are consistent
        computed_displacements = get_displacements(atoms, atoms_ideal)
        
        if displacements_from_array is not None:  # Make sure displacements are consistent
            # If the computed displacements are zero then the structure appears
            # to be already in the correct format
            computed_displacements_is_zero = np.allclose(computed_displacements, 0)
            displacements_is_same = np.allclose(computed_displacements, displacements_from_array)
            if not computed_displacements_is_zero and not displacements_is_same:
                raise ValueError('Structure {} has inconsistent displacement array'.format(atoms_index))
        
        # set the positions and displacements as the displacement passed the
        # consistent check
        atoms.arrays['displacements'] = computed_displacements
        atoms.positions = atoms_ideal.positions
        
        if np.allclose(computed_displacements, 0):
            logger.warning('Structure {} has displacements close to zero'.format(atoms_index))

        if calc:
            atoms.positions += atoms.arrays['displacements']
            atoms.calc = calc
            forces_from_supplied_calculator = atoms.get_forces()
            atoms.positions = atoms_ideal.positions
        else:
            forces_from_supplied_calculator = None

        atoms.calc = None

        # check force consistency
        forces = [forces_from_array,
                  forces_from_single_point_calculator,
                  forces_from_supplied_calculator]

        for f1, f2 in itertools.combinations(forces, r=2):
            if f1 is None or f2 is None:
                continue
            if not np.allclose(f1, f2):
                raise ValueError('Forces for structure {} not consistent'.format(atoms_index))

        for f in forces:
            if f is not None:
                atoms.arrays['forces'] = f
                break
        else:
            raise ValueError('No means to calculate forces for structure {}'.format(atoms_index))


def find_permutation(atoms: Atoms, atoms_ref: Atoms) -> List[int]:
    """ Returns the best permutation of atoms for mapping one
    configuration onto another.

    Parameters
    ----------
    atoms
        configuration to be permuted
    atoms_ref
        configuration onto which to map

    Examples
    --------
    After obtaining the permutation via
    ```
    p = find_permutation(atoms1, atoms2)
    ```
    the reordered structure ``atoms1[p]`` will give the closest match
    to ``atoms2``.
    """
    assert np.linalg.norm(atoms.cell - atoms_ref.cell) < 1e-6
    dist_matrix = get_distances(
        atoms.positions, atoms_ref.positions, cell=atoms_ref.cell, pbc=True)[1]
    permutation = []
    for i in range(len(atoms_ref)):
        dist_row = dist_matrix[:, i]
        permutation.append(np.argmin(dist_row))

    if len(set(permutation)) != len(permutation):
        raise Exception('Duplicates in permutation')
    for i, p in enumerate(permutation):
        if atoms[p].symbol != atoms_ref[i].symbol:
            raise Exception('Matching lattice sites have different occupation')
    return permutation


class Shell:
    """
    Neighbor Shell class

    Parameters
    ----------
    types : list or tuple
        atomic types for neighbor shell
    distance : float
        interatomic distance for neighbor shell
    count : int
        number of pairs in the neighbor shell
    """

    def __init__(self, types, distance, count=0):
        self.types = types
        self.distance = distance
        self.count = count

    def __str__(self):
        s = '{}-{}   distance: {:10.6f}    count: {}'.format(*self.types, self.distance, self.count)
        return s

    __repr__ = __str__


def get_neighbor_shells(atoms: Atoms, cutoff: float, dist_tol: float = 1e-5) -> List[Shell]:
    """ Returns a list of neighbor shells.

    Distances are grouped into shells via the following algorithm:

    1. Find smallest atomic distance `d_min`

    2. Find all pair distances in the range `d_min + 1 * dist_tol`

    3. Construct a shell from these and pop them from distance list

    4. Go to 1.

    Parameters
    ----------
    atoms
        configuration used for finding shells
    cutoff
        exclude neighbor shells which have a distance larger than this value
    dist_tol
        distance tolerance
    """

    # TODO: Remove this once this feature have been in ASE long enough
    try:
        from ase.neighborlist import neighbor_list
    except ImportError:
        raise ImportError('get_neighbor_shells uses new functionality from ASE'
                          ', please update ASE in order to use this function.')

    # get distances
    ijd = neighbor_list('ijd', atoms, cutoff)
    ijd = list(zip(*ijd))
    ijd.sort(key=lambda x: x[2])

    # sort into shells
    symbols = atoms.get_chemical_symbols()
    shells = []
    for i, j, d in ijd:
        types = tuple(sorted([symbols[i], symbols[j]]))
        for shell in shells:
            if abs(d - shell.distance) < dist_tol and types == shell.types:
                shell.count += 1
                break
        else:
            shell = Shell(types, d, 1)
            shells.append(shell)
    shells.sort(key=lambda x: (x.distance, x.types, x.count))

    # warning if two shells are within 2 * tol
    for i, s1 in enumerate(shells):
        for j, s2 in enumerate(shells[i+1:]):
            if s1.types != s2.types:
                continue
            if not s1.distance < s2.distance - 2 * dist_tol:
                logger.warning('Found two shells within 2 * dist_tol')

    return shells


def extract_parameters(fcs: ForceConstants, cs: ClusterSpace):
    """ Extracts parameters from force constants.

    This function can be used to extract parameters to create a
    ForceConstantPotential from a known set of force constants.
    The return values come from NumPy's `lstsq function
    <https://docs.scipy.org/doc/numpy/reference/generated/numpy.linalg.lstsq.html>`_.

    Parameters
    ----------
    fcs
        force constants
    cs
        cluster space
    """
    fcm = ForceConstantModel(fcs.supercell, cs)
    return np.linalg.lstsq(*fcm.get_fcs_sensing(fcs), rcond=None)[0]
