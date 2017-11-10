import itertools
import numpy as np
import itertools as it
import spglib as spg
from copy import deepcopy
from collections import Counter, defaultdict
from scipy.linalg import lu
from ase.neighborlist import NeighborList
from hiphive.core.atoms import Atom, Atoms, atom_to_spos
from hiphive.core.atom_list import AtomList
from hiphive.core.get_clusters import get_clusters
from hiphive.core.get_orbits import get_orbits
from hiphive.core.eigentensor_symmetrizer import symmetrize_tensor
from hiphive.io.logging import hiphive_logger
from timeit import default_timer as timer
from hiphive.core.utilities import rotation_to_cart_coord
logger = hiphive_logger.getChild('cs')


class ClusterSpace:
    '''This class provides functionality for instantiating force constant
    potential (FCP) objects.

    Attributes
    ----------
    prototype_struture : ASE Atoms object
        prototype structure; If this is a valid primitive cell it will be used
        else spglib will found a primitive cell based on the prototype
    cutoffs : list
        cutoff radii for different orders starting with second order
    sum_rules : bool
        If True the aucostic sum rules will be enforced by constraining the
        parameters.
    symprec : float
        numerical precision that will be used for analyzing the symmetry (this
        parameter will be forwarded to
        `spglib <https://atztogo.github.io/spglib/>`_)
    length_scale : float
        This will be used as a normalization constant for the eigentensors


    Examples
    --------
    To instantiate a FCP object, one has to specify a prototype structure and
    cutoff radii for each cluster order to be included. For example the
    following snippet will set up a FCP object for a BCC structure including
    second order terms up to a distance of 5.3 A and third order terms up to
    a size of 3.5 A.

    >>> from ase.build import bulk
    >>> prim = bulk('W', a=3.2)
    >>> fcp = ForceConstantPotential(prim, [5.3, 3.5])
    '''

    def __init__(self, prototype_structure, cutoffs,
                 sum_rules=True, symprec=1e-5, length_scale=0.1):
        
        logger.info('Initialize force constant potential...')
        
        logger.info('Symprec: {}'.format(symprec))
        self._symprec = symprec
        
        logger.info('Length scale: {}'.format(length_scale))
        self.length_scale = length_scale
        
        logger.info('Sum rules: {}'.format(sum_rules))
        self.sum_rules = sum_rules
        
        logger.info('Cutoffs: {}'.format(cutoffs))
        for i in range(len(cutoffs) - 1):
            assert cutoffs[i] >= cutoffs[i + 1]
        self._cutoffs = {order + 2: cutoff for order, cutoff in
                         enumerate(cutoffs)}

        logger.info('Prototype: {}'.format(prototype_structure))
        self.prototype_structure = None
        
        self.atom_list = AtomList()
        self.cluster_list = None
        self.rotation_matrices = []
        self.translation_vectors = []
        self.permutations = []
        self.prim = None
        self.spacegroup = None
        self.orbits = []
        self.constraint_vectors = None

        self._build(prototype_structure)

        if self.sum_rules:
            M = self.get_sum_rule_constraint_matrices()
            self.constraint_vectors = self._get_constraint_vectors(M)
        # Here is the rescaling
        for orb in self.orbits:
            for et in orb.eigentensors:
                et /= self.length_scale**(orb.order-1)

    @property
    def cutoffs(self):
        return self._cutoffs

    @property
    def symprec(self):
        return self._symprec


    def get_orbit_data(self):
        '''Retrieve detailed information about the force constant potential.

        Returns
        -------
        list
            a list of dictionaries, each of which represents one orbit and
            contains information concerning e.g.,

            * the index of the orbit (`index`)
            * the number of :term:`orientation families <orientation family>`
              (`orientation families`)
            * the prototypical cluster (`prototype index`, `prototype`)
            * the order of the force constant (`order`)
            * the geometric radius of the cluster (`radius`)
        '''
        data = []
        p = 0
        for orbit_index, orbit in enumerate(self.orbits):
            order = orbit.order
            d = {}
            d['index'] = orbit_index
            d['orientation families'] = len(orbit.orientation_families)
            d['prototype cluster index'] = orbit.prototype_index
            d['prototype cluster atom indices'] = \
                    self.cluster_list[orbit.prototype_index]
            types = []
            for a in self.cluster_list[orbit.prototype_index]:
                types.append(self.prim.numbers[self.atom_list[a][0]])
            d['prototype cluster atom types'] = types
            d['parameter indices'] = np.arange(p, p + len(orbit.eigentensors))\
                                       .tolist()
            p += len(orbit.eigentensors)
            d['order'] = order
            d['radius'] = orbit.radius
            d['maximum distance'] = orbit.maximum_distance
            d['geometrical order'] = \
                    len(set(d['prototype cluster atom indices']))
            d['eigentensors'] = orbit.eigentensors
            data.append(d)
        return data
    
    def print_summary(self):
        orbits = self.get_orbit_data()

        orbit_counts = Counter([orbit['order'] for orbit in orbits])
        param_counts = Counter()
        for orbit in orbits:
            param_counts.update([orbit['order']]*len(orbit['eigentensors']))
        cluster_counts = defaultdict(lambda: 0)
        for orbit in orbits:
            cluster_counts[orbit['order']] += orbit['orientation families']

        logger.info('------------Cluster Space Summary------------')
        logger.info('Spacegroup {}, symprec {}'.format(
            self.spacegroup, self.symprec))
        logger.info('Sum rule {}, length scale {}'.format(
            self.sum_rules, self.length_scale))
        logger.info('Cutoffs {:}'.format(self.cutoffs))
        for order in sorted(orbit_counts.keys()):
            logger.info('Order {}, #orbits {}, #params {}, #cluster {}'.format(
                order, orbit_counts[order], param_counts[order], cluster_counts[order]))
        logger.info('Cell:\n{}'.format(self.prim.cell))
        logger.info('Basis: {}'.format(self.prim.basis))
        logger.info('Numbers: {}'.format(self.prim.numbers))
        s = 'Total number of orbits {}, '.format(len(orbits))
        s += 'total number of params {}, '.format(sum(param_counts.values()))
        s += 'total number of clusters {} '.format(sum(cluster_counts.values()))
        logger.info(s)

    def _build(self, prototype_structure):
        '''This method builds the force constant potential

        The steps are
        1. Populate the permutation list
        2. Find the primitive cell
        3. Find the neighborhood
        4. Find all possible clusters
        5. Get all symmetries with spglib
        6. Categorize the orbits
        7. Finding the eigentensors of the orbits
        '''
        
        
        logger.info('Building force constant potential...')
        
        
        logger.info('Populating permutation list...')
        # Populate a list with all the different permutations possible from
        # order 2 up to the maximum order. Used as a lookup
        for order in self.cutoffs.keys():
            for perm in it.permutations(range(order)):
                self.permutations.append(list(perm))


        logger.info('Finding primitive cell...')
        # Uses spglib to find the standardized primitive cell of the structure
        start = timer()
        spgPrim = spg.standardize_cell(prototype_structure,
                                       no_idealize=True, to_primitive=True,
                                       symprec=self.symprec)
        # If the cell spglib finds has the same number of atoms as the one
        # provided by the user, the user probably intended to give a primitive
        # cell
        if False and len(spgPrim[1]) == len(prototype_structure):
            self.prim = Atoms(prototype_structure.copy())
        else:
            # Make sure that spglib does not give a strange primitive cell
            basis = spgPrim[1]
            if np.any(spgPrim[1] > (0.99)):
                logger.warning('Found basis close to 1:\n'
                               ' {}'.format(str(spgPrim[1])))
                basis = spgPrim[1].round(8) % 1
                logger.warning('Wrapping to:\n'
                               ' {}'.format(str(basis)))
            self.prim = Atoms(cell=spgPrim[0],
                              scaled_positions=basis,
                              numbers=spgPrim[2], pbc=True)
        logger.info('TIME: {:.3f}'.format(timer() - start))
        self.spacegroup = spg.get_spacegroup(self.prim, symprec=self.symprec)
        logger.info('Spacegroup: {}'.format(self.spacegroup))
        logger.info('Cell:\n{}'.format(self.prim.cell))
        logger.info('Basis: {}'.format(self.prim.basis))
        logger.info('Numbers: {}'.format(self.prim.numbers))

        
        # Populating the atom list with the center atoms
        for i in range(len(self.prim)):
            self.atom_list.append(Atom(i, [0, 0, 0]))


        logger.info('Finding neighbors...')
        # Find all the atoms which is neighbors to the atoms in the center cell
        start = timer()
        # The pair cutoff should be larger or equal than the others
        cutoffs = [self.cutoffs[2] / 2] * len(self.prim)
        nl = NeighborList(cutoffs=cutoffs, skin=0, self_interaction=True,
                          bothways=True)
        nl.build(self.prim)
        for i in range(len(self.prim)):
            for index, offset in zip(*nl.get_neighbors(i)):
                atom = Atom(index, offset)
                # Make sure a common neighbor is not added twice
                if atom not in self.atom_list:
                    self.atom_list.append(atom)
        # Do an extra run to see if near a new shell and throw waring if so
        nl = NeighborList(
            cutoffs=[(max(self.cutoffs.values()) + 0.01) / 2]
            * len(self.prim), skin=0, self_interaction=True,
            bothways=True)
        nl.build(self.prim)
        for i in range(len(self.prim)):
            for index, offset in zip(*nl.get_neighbors(i)):
                atom = Atom(index, offset)
                if atom not in self.atom_list:
                    logger.warning('Found atoms within 0.01 of cutoff')
                    break
            else:
                continue
            break
        logger.info('TIME: {:.3f}'.format(timer() - start))
        spos = [atom_to_spos(atom, self.prim.basis) for atom in self.atom_list]
        atoms = Atoms(cell=self.prim.cell,
                      scaled_positions=spos,
                      pbc=False)


        logger.info('Creating cluster list...')
        start = timer()
        self.cluster_list = get_clusters(atoms, self.cutoffs, len(self.prim))
        logger.info('TIME: {:.3f}'.format(timer() - start))
        logger.info('Found {} clusters'.format(len(self.cluster_list)))

        
        logger.info('Finding symmetries with spglib...')
        start = timer()
        symmetries = spg.get_symmetry_dataset(self.prim, symprec=self.symprec)
        logger.info('TIME: {:.3f}'.format(timer() - start))
        self.rotation_matrices = symmetries['rotations']
        self.translation_vectors = symmetries['translations'] % 1
        logger.info('Found {} symmetry operations'
                    ''.format(len(self.rotation_matrices)))


        logger.info('Populating orbits...')
        # I.e. categorize the clusters
        start = timer()
        self.orbits = get_orbits(self.cluster_list,
                                 self.atom_list,
                                 self.rotation_matrices,
                                 self.translation_vectors,
                                 self.permutations,
                                 self.prim)
        logger.info('TIME: {:.3f}'.format(timer() - start))
        logger.info('Found {} orbits'.format(len(self.orbits)))

        
        logger.info('Finding eigentensors...')
        start = timer()
        # Some orbits may not be allowed due to symmetry
        orbits_to_drop = []
        for orbit_index, orbit in enumerate(self.orbits):
            R_list = []
            p_list = []
            for eigensymmetry in orbit.eigensymmetries:
                scaled_R = self.rotation_matrices[eigensymmetry[0]]
                R = rotation_to_cart_coord(scaled_R, self.prim.cell)
                R_list.append(R)
                p_list.append(self.permutations[eigensymmetry[1]])
            cluster = self.cluster_list[orbit.prototype_index]
            ets = symmetrize_tensor(R_list, p_list, cluster)
            orbit.eigentensors = ets
            # If only the zero tensor make sure to add the orbit to the drop
            # list
            if not np.any(ets[0]):
                orbits_to_drop.append(orbit_index)
        # Temporary list of orbits to store the ones not to drop
        reduced_orbits = []
        # Loop over the orbits and notify the user if it will be dropped
        for i in range(len(self.orbits)):
            if i in orbits_to_drop:
                cluster = self.cluster_list[self.orbits[i].prototype_index]
                logger.info('  Dropping orbit {}: {}. Keeping clusters'.
                            format(i, cluster))
            else:
                reduced_orbits.append(self.orbits[i])
        self.orbits = reduced_orbits
        logger.info('TIME: {:.3f}'.format(timer() - start))
        # Print the total number of eigentensors found (the number of
        # parameters)
        nEts = 0
        for orbit in self.orbits:
            nEts += len(orbit.eigentensors)
        logger.info('Found {} eigentensors'.format(nEts))

    def get_sum_rule_constraint_matrices(self, tol=1e-12):
        '''Return the constraint matrices needed for imposing the
        (acoustic=translational) sum rule.

        Returns
        -------
        dict
            dictionary of constraint matrices, where the key is the order of
            the respective force constants objects

        '''
        logger.info('Precomputing eigentensors...')
        start = timer()
        # First we need the rotations in cartesian coordinates
        R_cart = []
        for R in self.rotation_matrices:
            R_cart.append(np.linalg.inv(np.dot(np.dot(self.prim.cell.T, R),
                                        np.linalg.inv(self.prim.cell.T))))
        # Create a lookup dict to store the eigentensors for each cluster
        lookup = {}
        for orbit_index, orbit in enumerate(self.orbits):
            for of in orbit.orientation_families:
                R = R_cart[of.symmetry_index]
                of.eigentensors = []
                # Transform the eigentensors to cart. coord.
                for et in orbit.eigentensors:
                    rotated_et = et.copy()
                    for i in range(orbit.order):
                        rotated_et = np.tensordot(rotated_et, R,
                                                  axes=((0,), (0,)))
                    of.eigentensors.append(rotated_et)
                # Loop over all the cluster, permute the indices of the
                # ofs eigentensor and store the result in the lookup
                for cluster_index, perm_index in zip(of.cluster_indices,
                                                     of.permutation_indices):
                    cluster = self.cluster_list[cluster_index]
                    perm = self.permutations[perm_index]
                    lookup[tuple(cluster)] = [et.transpose(perm) for et in
                                              of.eigentensors], orbit_index
        logger.info('TIME: {:.3f}'.format(timer() - start))

        logger.info('Finding irreducible parameters...')
        start = timer()
        # Make sure the orbits are sorted by order
        previous_order = 2
        for orbit in self.orbits:
            assert orbit.order >= previous_order
            previous_order = orbit.order

        # This is not the parameters but a mapping from order/index
        params = {}
        for orbit_index, orbit in enumerate(self.orbits):
            order = orbit.order
            if order not in params:
                params[order] = {}
                nParams = 0
            nParams_in_orbit = len(orbit.eigentensors)
            params[order][orbit_index] = \
                list(range(nParams, nParams + nParams_in_orbit))
            nParams += nParams_in_orbit

        M = {}
#        lc = np.zeros((3, 3, 3))
#        lc[0, 1, 2] = lc[1, 2, 0] = lc[2, 0, 1] = 1
#        lc[0, 2, 1] = lc[2, 1, 0] = lc[1, 0, 2] = -1
#        pos = [np.dot(spos, self.prim.cell) for spos in (atom_to_spos(atom, self.prim.basis) for atom in self.atom_list)]

        # This is better described in the documentation
        for order in params.keys():
            nParams = max(params[order][max(params[order])]) + 1
            M[order] = np.zeros((nParams, nParams))
            old_cluster = []
            for cluster_index, cluster in enumerate(self.cluster_list):
                if len(cluster) != order:
                    continue
                if old_cluster[:-1] == cluster[:-1]:
                    continue
                else:
                    old_cluster = cluster
                M_tmp = np.zeros((3**order, nParams))
#                M_tmp2 = np.zeros((3**order, nParams))
                cluster = list(cluster)
                for i in range(len(self.atom_list)):
                    cluster[-1] = i
                    try:
                        ets, orbit_index = lookup[tuple(sorted(cluster))]
                    except KeyError:
                        continue
                    inv_argsort = np.argsort(np.argsort(cluster))
                    ets = [et.transpose(inv_argsort) for et in ets]
                    for et, col in zip(ets, params[order][orbit_index]):
                        M_tmp[:, col] += et.flatten()
#                        M_tmp2[:, col] += np.einsum(lc, [0, 1, order+1],
#                            pos[i], [1], et,
#                            list(range(2, order + 2))).flatten()
#                M[order] = np.vstack((M[order], M_tmp, M_tmp2)).round(12)
                for i in range(M_tmp.shape[0]):
                    norm = np.linalg.norm(M_tmp[i,:])
                    if norm > tol:
                        M_tmp[i,:] /= norm
                    else:
                        M_tmp[i,:] = 0
                M[order] = np.vstack((M[order], M_tmp))
                M[order] = lu(M[order], permute_l=True)[1]
        self.sum_rule_constraint_matrices = M
        logger.info('TIME: {:.3f}'.format(timer() - start))
        return M

    @property
    def number_of_degrees_of_freedom(self):
        if self.sum_rules:
            return sum((cv.shape[0] for cv in self.constraint_vectors.values()))
        else:
            return sum((len(orb.eigentensors) for orb in self.orbits))

    def _get_constraint_vectors(self, constraint_matrices, tol=1e-12):
        '''Constructs the map from constrained parameters to the real parameters
        '''
        cvs = {}
        for order, M in constraint_matrices.items():
            cvs[order] = []
            M[np.abs(M) < tol] = 0
            _, eig_vals, eig_vecs = np.linalg.svd(M)
            for eig_val, eig_vec in zip(eig_vals, eig_vecs):
                if abs(eig_val) < tol:
                    eig_vec[np.abs(eig_vec) < tol] = 0
                    cvs[order].append(eig_vec)
            cvs[order] = np.array(cvs[order])
            for i, j in itertools.combinations(range(len(cvs[order])), 2):
                assert np.linalg.norm(cvs[order][i] - cvs[order][j]) > tol
                assert np.dot(cvs[order][i], cvs[order][j]) < tol
        return cvs

    def _map_parameters(self, parameters):
        assert len(parameters) == self.number_of_degrees_of_freedom
        if self.sum_rules:
            parameters_tmp = []
            n = 0
            for order in sorted(self.constraint_vectors):
                cv = self.constraint_vectors[order]
                params = parameters[n:n + cv.shape[0]]
                n += cv.shape[0]
                parameters_tmp.extend(np.dot(params, cv))
            parameters = parameters_tmp
        return parameters.copy()

    def copy(self):
        return deepcopy(self)
