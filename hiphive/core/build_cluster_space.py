import itertools
import numpy as np
import spglib as spg

from ase.neighborlist import NeighborList

from .atoms import Atom, Atoms
from .get_clusters import get_clusters
from .get_orbits import get_orbits
from .eigentensor_symmetrizer import symmetrize_tensor
from ..io.logging import logger, Progress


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
    nl = NeighborList(cutoffs=cutoffs, skin=0, cs_interaction=True,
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
        len(cs.prim), skin=0, cs_interaction=True,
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

def get_clusters(cs):
    # Convert the atom list from site/offset to scaled positions
    spos = [a.spos(self.prim.basis) for a in self._atom_list]
    # Make an atoms obect out of the scaled positions
    atoms = Atoms(cell=self.prim.cell,
                  scaled_positions=spos,
                  pbc=False)


    logger.info('Starting generating clusters')
    self._cluster_list = get_clusters(atoms, self.cutoffs, len(self.prim))
    logger.info('Finished generating clusters')


    # TODO: This functionality could be implemented in the cluster list
    count = Counter([len(c) for c in self._cluster_list])
    logger.info('Found {} clusters'.format(dict(count)))


def get_orbits(cs):
    # I.e. categorize the clusters
    self._orbits = get_orbits(self._cluster_list,
                              self._atom_list,
                              self.rotation_matrices,
                              self.translation_vectors,
                              self.permutations,
                              self.prim)
    # The count is used later too
    logger.info('Finished categorizing clusters')
    count = Counter([orbit.order for orbit in self.orbits])
    logger.info('Found {} orbits'.format(dict(count)))


def get_eigentensors(cs):

    # Some orbits may not be allowed due to symmetry. However we still want
    # to keep them for the sake for completeness
    orbits_to_drop = []
    # TODO: Refactor
    # For each order...
    for order in self.cutoffs.orders:
        logger.info('Order {}:'.format(order))
        # Init the progress bar
        bar = Progress(count[order])
        # ... loop over all orbits
        for orbit_index, orbit in enumerate(self.orbits):
            # skip the orbits not in the present order
            # (They should be in order) TODO: Assert this perhaps?
            if orbit.order != order:
                continue
            # Now assemble the lists with rotation matrices and
            # permutations vectors
            R_list = []
            p_list = []
            for eigensymmetry in orbit.eigensymmetries:
                scaled_R = self.rotation_matrices[eigensymmetry[0]]
                R = rotation_to_cart_coord(scaled_R, self.prim.cell)
                R_list.append(R)
                p_list.append(self._permutations[eigensymmetry[1]])
            cluster = self._cluster_list[orbit.prototype_index]
            # Send in the eigensymmetries for the cluster and get the
            # eigentensors
            ets = symmetrize_tensor(R_list, p_list, cluster)
            orbit.eigentensors = ets
            # If the returned eigentensor list is empty, add the orbit to
            # the drop list
            if not ets:
                orbits_to_drop.append(orbit_index)
            # Update the progress bar
            bar.tick()
        # Close the progress bar (and print time)
        bar.close()
    # Temporary list of orbits to store the ones not to drop


def drop_orbits(cs):
    reduced_orbits = []
    self._dropped_orbits = []  # This list will keep the dropped orbits
    # TODO: refactor
    # Loop over the orbits and notify the user if it will be dropped
    for i in range(len(self.orbits)):
        if i in orbits_to_drop:
            cluster = self._cluster_list[self.orbits[i].prototype_index]
            logger.info('  Dropping orbit {}: {}'.format(i, cluster))
            # Either it is archived
            self._dropped_orbits.append(self.orbits[i])
        else:
            # or kept
            reduced_orbits.append(self.orbits[i])
    self._orbits = reduced_orbits
    logger.info('Finished finding eigentensors')
    if orbits_to_drop:
        logger.info('Found {} orbits after drop'.format(len(self.orbits)))

    n_ets = dict()
    for order in self.cutoffs.orders:
        n_ets[order] = sum(len(orb.eigentensors) for orb in self.orbits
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

    logger.debug('Creating cluster list...')
    get_clusters(cs)

    logger.info('Starting categorizing clusters')
    get_orbits(cs)

    logger.info('Starting finding eigentensors')
    get_eigentensors(cs)

    logger.debug('Dropping orbits...')
    drop_orbits(cs)

    logger.info('Starting constructing constraint matrices')
    M = get_sum_rule_constraint_matrices(self)
    self._constraint_matrices = M
    logger.info('Finished constructing constraint matrices')

    # If the sum rules should be enforced calculate the constraint matrices
    # and find their null space to give the constraint vectors
    if self.sum_rules:

        logger.info('Starting constructing constraint vectors')
        cvs = _get_constraint_vectors(self, M)
        self._constraint_vectors = cvs

        # Normalize cv by L1 in place
        for cv in cvs.values():
            for i, row in enumerate(cv):
                cv[i, :] /= sum(abs(row))

        logger.info('Finished constructing constraint vectors')
    # Here is the rescaling.
    # TODO: refactor
    ets_is_integer = True
    for orbit in self.orbits:
        for et in orbit.eigentensors:
            if et.dtype == np.float64:
                ets_is_integer = False
                break
        else:
            continue
        break
    if ets_is_integer:
        for orbit in self.orbits:
            rescale = self.length_scale**(orbit.order - 1)
            for et in orbit.eigentensors:
                assert np.allclose(et, et.round())
                assert et.dtype == np.int64
                et *= max(round(1/rescale), 1)
            if self.sum_rules:
                for of in orbit.orientation_families:
                    for et in of.eigentensors:
                        assert np.allclose(et, et.round())
                        assert et.dtype == np.int64
                        et *= max(round(1/rescale), 1)
    else:
        for orbit in self.orbits:
            rescale = self.length_scale**(orbit.order - 1)
            for et in orbit.eigentensors:
                et = et.astype(np.float64)
                et /= rescale
            if self.sum_rules:
                for of in orbit.orientation_families:
                    for et in of.eigentensors:
                        et = et.astype(np.float64)
                        et /= rescale

    n_dofs = {order: self._get_number_of_dofs(order) for order in
              self.cutoffs.orders}
    logger.info('Number of degrees of freedom: {}'.format(n_dofs))

