import itertools
import numpy as np
import spglib as spg
from collections import defaultdict

from ase.neighborlist import NeighborList

from .atoms import Atom, Atoms
from .get_clusters import get_clusters
from .get_orbits import get_orbits
from .eigentensor_symmetrizer import symmetrize_tensor
from ..io.logging import logger, Progress
from .eigentensor_symmetrizer import get_eigentensors
from .sum_rules import get_constraint_map
from .tensors import rotate_tensor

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
    logger.info('Spacegroup: {}'.format(cs.spacegroup))
    logger.info('Unique atoms: {}'.format(len(set(cs.wyckoff_sites))))
    logger.info('Symmetry operations: {}'
                ''.format(len(cs.rotation_matrices)))
    logger.debug('Cell:\n{}'.format(cs._prim.cell))
    logger.debug('Basis:\n{}'.format(cs._prim.basis))
    logger.debug('Numbers: {}'.format(cs._prim.numbers))


def get_neighbors(cs):
    # Populating the atom list with the center atoms
    for i in range(len(cs.prim)):
        cs._atom_list.append(Atom(i, [0, 0, 0]))

    # TODO: Large scope, refactor!
    logger.info('Cutoffs\n{}'.format(cs.cutoffs))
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
    logger.debug('Finished finding neighbors')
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
    counter = defaultdict(lambda: 0)
    for c in cs._cluster_list:
        counter[len(c)] += 1
    logger.info('Number of force constants: {}'.format(dict(counter)))
    counter = defaultdict(lambda: 0)
    for c in cs._cluster_list:
        counter[len(set(c))] += 1
    logger.info('Number of clusters: {}'.format(dict(counter)))


def _get_orbits(cs):
    # TODO: Check scaled/cart
    cs._orbits = get_orbits(cs._cluster_list,
                            cs._atom_list,
                            cs.rotation_matrices,
                            cs.translation_vectors,
                            cs.permutations,
                            cs.prim)
    counter = defaultdict(lambda: 0)
    for orb in cs._orbits:
        counter[orb.order] += 1
    logger.info('Number of orbits: {}'.format(dict(counter)))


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

    logger.debug('Finding neighbors')
    get_neighbors(cs)

    logger.debug('Starting generating clusters')
    _get_clusters(cs)
    logger.debug('Finished generating clusters')

    logger.info('Starting categorizing clusters')
    _get_orbits(cs)
    logger.info('Finished categorizing clusters')

    logger.info('Starting finding eigentensors')
    get_eigentensors(cs)
    logger.info('Finished finding eigentensors')

    logger.debug('Dropping orbits...')
    drop_orbits(cs)

    logger.debug('Rotating eigentensors...')
    populate_ofs_with_ets(cs)

    logger.debug('Constructing constraint map')
    get_constraint_map(cs)

    rescale_eigentensors(cs)

    normalize_constraint_vectors(cs)

    rotate_eigentensors(cs)
    logger.debug('Finished building ClusterSpace')

    from .timings import timings
    print(timings)


def populate_ofs_with_ets(cs):

    # Create a lookup dict to store the eigentensors for each cluster
    for orbit_index, orbit in enumerate(cs.orbits):
        for of in orbit.orientation_families:
            R = cs.rotation_matrices[of.symmetry_index]
            R_inv = np.linalg.inv(R)
            assert np.allclose(R_inv, R_inv.round(0)), (R_inv, R)
            tmp = R_inv
            R_inv = R_inv.astype(np.int64)
            assert np.allclose(R_inv, tmp)
            of.eigentensors = []
            for et in orbit.eigentensors:
                rotated_et = rotate_tensor(et, R_inv)
                assert rotated_et.dtype == np.int64
                of.eigentensors.append(rotated_et)


def rotate_eigentensors(cs):
    V = np.linalg.inv(cs.prim.cell.T)
    for orb in cs.orbits:
        orb.eigentensors = [rotate_tensor(et, V) for et in orb.eigentensors]
        for of in orb.orientation_families:
            of.eigentensors = [rotate_tensor(et, V) for et in of.eigentensors]

def normalize_constraint_vectors(cs):
    M = cs._cvs

    norms = np.zeros(M.shape[1])
    for c, v in zip(M.col, M.data):
        norms[c] += v**2
    for i in range(len(norms)):
        norms[i] = np.sqrt(norms[i])
    for i, c in enumerate(M.col):
        M.data[i] /= norms[c]

def rescale_eigentensors(cs):
    for orbit in cs.orbits:
        norm = cs.length_scale**orbit.order
        ets = orbit.eigentensors
        for i, et in enumerate(ets):
            ets[i] = et.astype(np.float64)
            ets[i] /= norm
        for of in orbit.orientation_families:
            ets = of.eigentensors
            for i, et in enumerate(ets):
                ets[i] = et.astype(np.float64)
                ets[i] /= norm

    orders = []
    for orbit in cs.orbits:
        for et in orbit.eigentensors:
            orders.append(orbit.order)

    M = cs._cvs
    for i, r in enumerate(M.row):
        M.data[i] *= cs.length_scale**orders[r]
