import itertools
import numpy as np
import spglib as spg

from ase.neighborlist import NeighborList

from .atoms import Atom, Atoms
from .get_clusters import get_clusters
from .get_orbits import get_orbits
from .eigentensor_symmetrizer import symmetrize_tensor
from ..io.logging import logger, Progress
from .eigentensor_symmetrizer import get_eigentensors
from .sum_rules import get_sum_rule_constraint_matrices, _get_constraint_vectors

def get_permutations(cs):
    for order in cs.cutoffs.orders:
        for permutation in itertools.permutations(range(order)):
            cs._permutations.append(permutation)


# TODO: tol
# TODO: which primitive cell to use
def get_primitive_cell(cs, prototype_structure):
    spgPrim = spg.standardize_cell(prototype_structure,
                                   no_idealize=True, to_primitive=True,
                                   symprec=cs.symprec)
    basis = spgPrim[1]
    if np.any(spgPrim[1] > (0.99)):
        logger.debug('Found basis close to 1:\n' +
                     ' {}'.format(str(spgPrim[1])))
        basis = spgPrim[1].round(8) % 1
        logger.debug('Wrapping to:\n' +
                     ' {}'.format(str(basis)))
    cs._prim = Atoms(cell=spgPrim[0],
                     scaled_positions=basis,
                     numbers=spgPrim[2], pbc=True)


# TODO: tol
def get_symmetry_data(cs):
    cs._symmetry_dataset = \
        spg.get_symmetry_dataset(cs.prim, symprec=cs.symprec)
    logger.info('Found Spacegroup: {}'.format(cs.spacegroup))
    logger.debug('Cell:\n{}'.format(cs._prim.cell))
    logger.debug('Basis: {}'.format(cs._prim.basis))
    logger.debug('Numbers: {}'.format(cs._prim.numbers))
    logger.info('Found {} symmetry operations'
                ''.format(len(cs.rotation_matrices)))


def get_neighbors(cs):
    # Populating the atom list with the center atoms
    for i in range(len(cs.prim)):
        cs._atom_list.append(Atom(i, [0, 0, 0]))

    # TODO: Large scope, refactor!
    logger.info('Using cutoffs\n{}'.format(cs.cutoffs))
    # Find all the atoms which is neighbors to the atoms in the center cell
    # The pair cutoff should be larger or equal than the others
    # TODO: fix how cutoffs access larges cutoff
    cutoffs = [cs.cutoffs.max_cutoff / 2] * len(cs.prim)
    nl = NeighborList(cutoffs=cutoffs, skin=0, self_interaction=True,
                      bothways=True)
    nl.update(cs.prim)
    for i in range(len(cs.prim)):
        for index, offset in zip(*nl.get_neighbors(i)):
            atom = Atom(index, offset)
            # Make sure a common neighbor is not added twice
            # TODO: Can nl be initialized so this doesn't happen? Should
            # atom_list take care of this i.g. atom_set
            if atom not in cs._atom_list:
                cs._atom_list.append(atom)
    # Do an extra run to see if near a new shell and throw warning if so
    # TODO: Also why this should be refactored
    # TODO: Fix random tol 0.01
    nl = NeighborList(
        cutoffs=[(cs.cutoffs.max_cutoff + 0.01) / 2] *
        len(cs.prim), skin=0, self_interaction=True,
        bothways=True)  # TODO: Fix these ugly lines
    nl.update(cs.prim)
    # TODO: Get rid of breaks and continues
    # Do the same thing again...
    for i in range(len(cs.prim)):
        for index, offset in zip(*nl.get_neighbors(i)):
            atom = Atom(index, offset)
            # ... and check that no new atom is found
            if atom not in cs._atom_list:
                logger.warning('Found atoms within 0.01 of cutoff')
                break
        else:
            continue
        break
    logger.info('Finished finding neighbors')
    logger.info('Found {0} center atom{3}'
                ' with {1} images'
                ' totaling {2} atoms'
                .format(len(cs.prim),
                        len(cs._atom_list) - len(cs.prim),
                        len(cs._atom_list),
                        's' if len(cs.prim) > 1 else ''))

def _get_clusters(cs):
    # Convert the atom list from site/offset to scaled positions
    spos = [a.spos(cs.prim.basis) for a in cs._atom_list]
    # Make an atoms obect out of the scaled positions
    atoms = Atoms(cell=cs.prim.cell,
                  scaled_positions=spos,
                  pbc=False)

    cs._cluster_list = get_clusters(atoms, cs.cutoffs, len(cs.prim))


def _get_orbits(cs):
    # TODO: Check scaled/cart
    cs._orbits = get_orbits(cs._cluster_list,
                            cs._atom_list,
                            cs.rotation_matrices,
                            cs.translation_vectors,
                            cs.permutations,
                            cs.prim)


def drop_orbits(cs):
    orbits_to_drop = []
    for i, orbit in enumerate(cs.orbits):
        if not orbit.eigentensors:
            orbits_to_drop.append(i)

    reduced_orbits = []
    cs._dropped_orbits = []

    for i in range(len(cs.orbits)):
        if i in orbits_to_drop:
            cluster = cs._cluster_list[cs.orbits[i].prototype_index]
            logger.info('  Dropping orbit {}: {}'.format(i, cluster))
            cs._dropped_orbits.append(cs.orbits[i])
        else:
            reduced_orbits.append(cs.orbits[i])
    cs._orbits = reduced_orbits

    logger.info('Found {} orbits after drop'.format(len(cs.orbits)))

    n_ets = dict()
    for order in cs.cutoffs.orders:
        n_ets[order] = sum(len(orb.eigentensors) for orb in cs.orbits
                           if orb.order == order)
    logger.info('Found {} eigentensors'.format(n_ets))


def build_cluster_space(cs, prototype_structure):

    logger.debug('Populating permutation list...')
    get_permutations(cs)

    logger.debug('Finding primitive cell...')
    get_primitive_cell(cs, prototype_structure)

    logger.debug('Finding symmetries...')
    get_symmetry_data(cs)

    logger.info('Starting finding neighbors')
    get_neighbors(cs)

    logger.info('Creating cluster list...')
    _get_clusters(cs)

    logger.info('Starting categorizing clusters')
    _get_orbits(cs)

    logger.info('Starting finding eigentensors')
    get_eigentensors(cs)

    logger.debug('Dropping orbits...')
    drop_orbits(cs)

    logger.info('Starting constructing constraint matrices')
    get_sum_rule_constraint_matrices(cs)

    logger.info('Starting constructing constraint vectors')
    _get_constraint_vectors(cs)

    #normalize_constraint_vectors(cs)

    #rescale_eigentensors(cs)
