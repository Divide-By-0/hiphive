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
from hiphive.core.utilities import Progress
from hiphive.core.utilities import Cutoffs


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
        
        self._symprec = symprec
        self._length_scale = length_scale
        self._sum_rules = sum_rules
        self._cutoffs = Cutoffs(cutoffs)
        self._atom_list = AtomList()
        self._cluster_list = None
        self._rotation_matrices = []
        self._translation_vectors = []
        self._permutations = []
        self._prim = None
        self._spacegroup = None
        self._orbits = []
        self._constraint_vectors = None

        self._build(prototype_structure)

        if self.sum_rules:
            M = self.get_sum_rule_constraint_matrices()
            self._constraint_matrices = M
            self._constraint_vectors = self._get_constraint_vectors(M)

        # Here is the rescaling
        for orbit in self.orbits:
            rescale = self.length_scale**(orbit.order - 1)
            for eigentensor in orbit.eigentensors:
                if eigentensor.dtype == int:
                    logger.debug('Rescaling int')
                    eigentensor *= max(int(1/rescale), 1)
                else:
                    eigentensor /= rescale
            for of in orbit.orientation_families:
                for eigentensor in of.eigentensors:
                    if eigentensor.dtype == int:
                        logger.debug('Rescaling int')
                        eigentensor *= max(int(1/rescale), 1)
                    else:
                        eigentensor /= rescale
                
        logger.info('Number of degrees of freedom: {}'
                    .format(self.num_degrees_of_freedom))


    @property
    def permutations(self):
        return self._permutations
    @property
    def cutoffs(self):
        return self._cutoffs

    @property
    def symprec(self):
        return self._symprec

    @property
    def length_scale(self):
        return self._length_scale

    @property
    def prim(self):
        return self._prim.copy()

    @property
    def sum_rules(self):
        return self._sum_rules

    @property
    def spacegroup(self):
        return self._spacegroup

    @property
    def atom_list(self):
        return self._atom_list

    @property
    def cluster_list(self):
        return self._cluster_list

    @property
    def num_degrees_of_freedom(self):
        if self.sum_rules:
            return sum((cv.shape[0] for cv in self._constraint_vectors.values()))
        else:
            return sum((len(orb.eigentensors) for orb in self.orbits))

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
            * the geometric size of the cluster (`size`)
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
                types.append(self._prim.numbers[self._atom_list[a][0]])
            d['prototype cluster atom types'] = types
            d['parameter indices'] = np.arange(p, p + len(orbit.eigentensors))\
                                       .tolist()
            p += len(orbit.eigentensors)
            d['order'] = order
            d['size'] = orbit.size
            d['maximum distance'] = orbit.maximum_distance
            d['geometrical order'] = \
                    len(set(d['prototype cluster atom indices']))
            d['eigentensors'] = orbit.eigentensors
            data.append(d)
        return data
    
    def __str__(self):
        orbits = self.get_orbit_data()

        orbit_counts = Counter([orbit['order'] for orbit in orbits])
        param_counts = Counter()
        for orbit in orbits:
            param_counts.update([orbit['order']]*len(orbit['eigentensors']))
        cluster_counts = defaultdict(lambda: 0)
        for orbit in orbits:
            cluster_counts[orbit['order']] += orbit['orientation families']
        s = ''
        s += ('Spacegroup: {}\n'.format(self.spacegroup))
        s += ('Symprec: {}\n'.format(self.symprec))
        s += ('Sum rules: {}\n'.format(self.sum_rules))
        s += ('length scale {}\n'.format(self.length_scale))
        s += ('Cutoffs {:}\n'.format(self.cutoffs))
        for order in sorted(orbit_counts.keys()):
            s += ('Order {}, #orbits {}, #params {}, #cluster {}\n'.format(
                  order, orbit_counts[order], param_counts[order],
                  cluster_counts[order]))
        s += ('Cell:\n{}\n'.format(self.prim.cell))
        s += ('Basis: {}\n'.format(self.prim.basis))
        s += ('Numbers: {}\n'.format(self.prim.numbers))
        s += 'Total number of orbits {}, '.format(len(orbits))
        s += 'total number of params {}, '.format(sum(param_counts.values()))
        s += 'total number of clusters {}'.format(sum(cluster_counts.values()))
        return s

    def __repr__(self):
        return self.__str__()

    def _build(self, prototype_structure):
        '''This internal method builds the cluster space

        The steps are
        1. Populate the permutation list
        2. Find the primitive cell
        3. Find the neighborhood
        4. Find all possible clusters
        5. Get all symmetries with spglib
        6. Categorize the orbits
        7. Finding the eigentensors of the orbits
        '''
        
        logger.debug('Populating permutation list...')
        # Populate a list with all the different permutations possible from
        # order 2 up to the maximum order. Used as a lookup
        for order in self.cutoffs.keys():
            for perm in it.permutations(range(order)):
                self._permutations.append(list(perm))


        logger.debug('Finding primitive cell...')
        # Uses spglib to find the standardized primitive cell of the structure
        spgPrim = spg.standardize_cell(prototype_structure,
                                       no_idealize=True, to_primitive=True,
                                       symprec=self.symprec)
        # If the cell spglib finds has the same number of atoms as the one
        # provided by the user, the user probably intended to give a primitive
        # cell
        if len(spgPrim[1]) == len(prototype_structure):
            logger.info('Using prototype structure as primitive')
            self._prim = Atoms(prototype_structure.copy())
        else:
            # Make sure that spglib does not give a strange primitive cell
            basis = spgPrim[1]
            if np.any(spgPrim[1] > (0.99)):
                logger.warning('Found basis close to 1:\n'
                               ' {}'.format(str(spgPrim[1])))
                basis = spgPrim[1].round(8) % 1
                logger.warning('Wrapping to:\n'
                               ' {}'.format(str(basis)))
            self._prim = Atoms(cell=spgPrim[0],
                              scaled_positions=basis,
                              numbers=spgPrim[2], pbc=True)
        self._spacegroup = spg.get_spacegroup(self.prim, symprec=self.symprec)
        logger.info('Found Spacegroup: {}'.format(self.spacegroup))
        logger.debug('Cell:\n{}'.format(self._prim.cell))
        logger.debug('Basis: {}'.format(self._prim.basis))
        logger.debug('Numbers: {}'.format(self._prim.numbers))

        
        # Populating the atom list with the center atoms
        for i in range(len(self.prim)):
            self._atom_list.append(Atom(i, [0, 0, 0]))


        logger.debug('Finding neighbors...')
        # Find all the atoms which is neighbors to the atoms in the center cell
        # The pair cutoff should be larger or equal than the others
        cutoffs = [self.cutoffs[2] / 2] * len(self.prim)
        nl = NeighborList(cutoffs=cutoffs, skin=0, self_interaction=True,
                          bothways=True)
        nl.build(self.prim)
        for i in range(len(self.prim)):
            for index, offset in zip(*nl.get_neighbors(i)):
                atom = Atom(index, offset)
                # Make sure a common neighbor is not added twice
                if atom not in self._atom_list:
                    self._atom_list.append(atom)
        # Do an extra run to see if near a new shell and throw warning if so
        nl = NeighborList(
            cutoffs=[(max(self.cutoffs.values()) + 0.01) / 2]
            * len(self.prim), skin=0, self_interaction=True,
            bothways=True)
        nl.build(self.prim)
        for i in range(len(self.prim)):
            for index, offset in zip(*nl.get_neighbors(i)):
                atom = Atom(index, offset)
                if atom not in self._atom_list:
                    logger.warning('Found atoms within 0.01 of cutoff')
                    break
            else:
                continue
            break
        logger.info('Found {} atoms in total'.format(len(self._atom_list)))

        logger.info('Creating cluster list...')
        spos = [atom_to_spos(atom, self.prim.basis) for atom in self._atom_list]
        atoms = Atoms(cell=self.prim.cell,
                      scaled_positions=spos,
                      pbc=False)
        self._cluster_list = get_clusters(atoms, self.cutoffs, len(self.prim))
        logger.info('Found {} clusters in total'
                    .format(len(self._cluster_list)))


        logger.debug('Finding symmetries with spglib...')
        symmetries = spg.get_symmetry_dataset(self.prim, symprec=self.symprec)
        self._rotation_matrices = symmetries['rotations']
        self._translation_vectors = symmetries['translations'] % 1
        logger.info('Found {} symmetry operations'
                    ''.format(len(self._rotation_matrices)))


        logger.info('Populating orbits...')
        # I.e. categorize the clusters
        self.orbits = get_orbits(self._cluster_list,
                                 self._atom_list,
                                 self._rotation_matrices,
                                 self._translation_vectors,
                                 self._permutations,
                                 self._prim)
        logger.info('Found {} orbits'.format(len(self.orbits)))
        
        logger.info('Finding eigentensors...')
        # Some orbits may not be allowed due to symmetry
        orbits_to_drop = []
        bar = Progress(len(self.orbits))
        for orbit_index, orbit in enumerate(self.orbits):
            R_list = []
            p_list = []
            for eigensymmetry in orbit.eigensymmetries:
                scaled_R = self._rotation_matrices[eigensymmetry[0]]
                R = rotation_to_cart_coord(scaled_R, self.prim.cell)
                R_list.append(R)
                p_list.append(self._permutations[eigensymmetry[1]])
            cluster = self._cluster_list[orbit.prototype_index]
            ets = symmetrize_tensor(R_list, p_list, cluster)
            orbit.eigentensors = ets
            # If only the zero tensor make sure to add the orbit to the drop
            # list
            if not ets:
                orbits_to_drop.append(orbit_index)
            bar.tick()
        bar.close()
        # Temporary list of orbits to store the ones not to drop
        reduced_orbits = []
        # Loop over the orbits and notify the user if it will be dropped
        for i in range(len(self.orbits)):
            if i in orbits_to_drop:
                cluster = self._cluster_list[self.orbits[i].prototype_index]
                logger.info('  Dropping orbit {}: {}. Keeping clusters'.
                            format(i, cluster))
            else:
                reduced_orbits.append(self.orbits[i])
        integer_ets = True
        for orbit in self.orbits:
            for et in orbit.eigentensors:
                if not np.allclose(et,et.round(0)):
                    integer_ets = False
        if integer_ets:
            for orb in self.orbits:
                for i, et in enumerate(orb.eigentensors):
                    orb.eigentensors[i] = np.int64(et.round(0))

        self.orbits = reduced_orbits
        if orbits_to_drop:
            logger.info('Found {} orbits after drop'.format(len(self.orbits)))
        # Print the total number of eigentensors found (the number of
        # parameters)
        nEts = sum((len(orb.eigentensors) for orb in self.orbits))
        logger.info('Found {} eigentensors'.format(nEts))

    def get_sum_rule_constraint_matrices(self, rotational=False, tol=1e-12):
        '''Return the constraint matrices needed for imposing the
        (acoustic=translational) sum rule.

        Returns
        -------
        dict
            dictionary of constraint matrices, where the key is the order of
            the respective force constants objects

        '''
        logger.info('Precomputing eigentensors...')
        # First we need the rotations in cartesian coordinates
        R_cart = []
        for R in self._rotation_matrices:
            R_cart.append(rotation_to_cart_coord(R, self.prim.cell))
        # Create a lookup dict to store the eigentensors for each cluster
        lookup = {}
        tot = sum((len(orb.orientation_families) for orb in self.orbits))
        bar = Progress(tot)
        for orbit_index, orbit in enumerate(self.orbits):
            for of in orbit.orientation_families:
                R = R_cart[of.symmetry_index]
                of.eigentensors = []
                # Transform the eigentensors to cart. coord.
                for et in orbit.eigentensors:
                    rotated_et = et.copy()
                    for i in range(orbit.order):
                        rotated_et = np.tensordot(rotated_et, R.T,
                                                  axes=((0,), (0,)))
                    of.eigentensors.append(rotated_et)
                # Loop over all the cluster, permute the indices of the
                # ofs eigentensor and store the result in the lookup
                for cluster_index, perm_index in zip(of.cluster_indices,
                                                     of.permutation_indices):
                    cluster = self._cluster_list[cluster_index]
                    perm = self._permutations[perm_index]
                    lookup[tuple(cluster)] = [et.transpose(perm) for et in
                                              of.eigentensors], orbit_index
                bar.tick()
        bar.close()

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
        if rotational:
            lc = np.zeros((3, 3, 3))
            lc[0, 1, 2] = lc[1, 2, 0] = lc[2, 0, 1] = 1
            lc[0, 2, 1] = lc[2, 1, 0] = lc[1, 0, 2] = -1
            pos = []
            for atom in self._atom_list:
                spos = atom_to_spos(atom, self._prim.basis)
                pos.append(np.dot(spos, self._prim.basis))

        logger.info('Constructing constraint matrices...')
        # This is better described in the documentation
        for order in params.keys():
            nParams = max(params[order][max(params[order])]) + 1
            M[order] = np.zeros((nParams, nParams))
            old_cluster = []
            logger.info('Order {}: '.format(order))
            bar = Progress(len(self._cluster_list))
            #smallest_nonzero = np.inf
            #sizes = defaultdict(lambda : 0)
            for cluster_index, cluster in enumerate(self._cluster_list):
                bar.tick()
                if len(cluster) != order:
                    continue
                if old_cluster[:-1] == cluster[:-1]:
                    continue
                else:
                    old_cluster = cluster
                M_aco = np.zeros((3**order, nParams))
                if rotational:
                    M_rot = np.zeros((3**order, nParams))
                cluster = list(cluster)
                for i in range(len(self._atom_list)):
                    cluster[-1] = i
                    try:
                        ets, orbit_index = lookup[tuple(sorted(cluster))]
                    except KeyError:
                        continue
                    inv_argsort = np.argsort(np.argsort(cluster))
                    ets = [et.transpose(inv_argsort) for et in ets]
                    for et, col in zip(ets, params[order][orbit_index]):
                        M_aco[:, col] += et.flatten()
                        if rotational:
                            print('HERPDERP')
                            M_rot[:, col] += np.einsum(lc, [0, 1, order+1],
                                pos[i], [1], et,
                                list(range(2, order + 2))).flatten()
                if rotational:
                    print('HERPDERP')
                    M[order] = np.vstack((M[order], M_aco, M_rot)).round(12)
                #mean = np.mean(M_aco)
                #logs, counts = np.unique(np.floor(np.log10(np.abs(M_aco.flatten()))),
                #                         return_counts=True)
                #for l, c in zip(logs, counts):
                #    sizes[l] += c
                

                #if mean > tol:
                #    M_aco /= np.mean(M_aco)
                #M_aco[M_aco < tol] = 0
#                for i in range(M_aco.shape[0]):
#                    norm = np.linalg.norm(M_aco[i,:])
#                    if norm > tol:
#                        M_aco[i,:] /= norm
#                    else:
#                        M_aco[i,:] = 0
                #bool_mat = M_aco > 0
                #if np.any(bool_mat):
                #    tmp = np.min(M_aco[bool_mat])
                #    if tmp < smallest_nonzero:
                #        smallest_nonzero = tmp
                M[order] = np.vstack((M[order], M_aco))
            M[order] = lu(M[order], permute_l=True)[1]
            M[order] = M[order].round(12)
            #logger.debug('Sizes in raw M {:}'
            #             .format(sorted(dict(sizes))))
            bar.close()
        for m in M.values():
            m[:] = m.round(12)
            #m[np.abs(m) < 1e-10] = 0
            #m[np.bitwise_and(np.abs(m) > 1-1e-10, np.abs(m) < 1+1e-10)] = 1
        return M


    def _get_constraint_vectors(self, constraint_matrices, tol=1e-11):
        '''Constructs the map from constrained parameters to the real parameters
        '''
        logger.info('Computing constraint vectors')
        cvs = {}
        for order, M in constraint_matrices.items():
            logger.info('Order {}'.format(order))
            cvs[order] = []
            #nZero = np.count_nonzero(M == 0)
            #nSmall = np.count_nonzero(np.abs(M) < tol)
            #nMedium = np.count_nonzero(np.abs(M) < 10*tol)
            #logger.debug(
            #    'Constraint matrix order {}: zero={}, small={}, medium={}'
            #    .format(order, nZero, nSmall, nMedium))
            #if nMedium > nSmall:
            #    logger.warning(
            #        'Found at least {} small numbers in constraint matrix for\
            #        order {}'
            #        .format(nMedium - nSmall, order))
            #M[np.abs(M) < tol] = 0
            #print(np.unique(np.floor(np.log10(np.abs(M))),return_counts=True))
            import sympy
            dim = M.shape[1]
            M = sympy.SparseMatrix(M)
            nullspace = M.nullspace()
            eig_vecs = []
            
            for col in nullspace:
                tmp = np.zeros(dim)
                for i, num in enumerate(col):
                    tmp[i] = np.float64(num)
                eig_vecs.append(tmp)
            eig_vals = np.zeros(len(eig_vecs))
            eigen_tensors = []
            #_, eig_vals, eig_vecs = np.linalg.svd(M)
            #nSmall = np.count_nonzero(np.abs(eig_vals) < tol)
            #nMedium = np.count_nonzero(np.abs(eig_vals) < 10*tol)
            #logger.debug('Eigen values order {}: small={}, medium={}'
            #             .format(order, nSmall, nMedium))
            #if nMedium > nSmall:
            #    logger.warning(
            #        'Found at least {} small eigenvalues for\
            #        order {}'
            #        .format(nMedium - nSmall, order))
            for i, (eig_val, eig_vec) in enumerate(zip(eig_vals, eig_vecs)):
                if abs(eig_val) < tol:
                    #nSmall = np.count_nonzero(eig_vec[np.abs(eig_vec) < tol])
                    #nMedium = np.count_nonzero(eig_vec[np.abs(eig_vec) < 10*tol])
                    #logger.debug('Found {} small and {} medium in ev {}'
                    #             .format(nSmall, nMedium, i))
                    #eig_vec[np.abs(eig_vec) < tol] = 0
                    cvs[order].append(eig_vec)
            cvs[order] = np.array(cvs[order]).round(14)
            for i, j in itertools.combinations(range(len(cvs[order])), 2):
                norm = np.linalg.norm(cvs[order][i] - cvs[order][j])
                txt = 'Diff norm of cv {} and cv {} of order {} is {}'\
                      .format(i,j,order, norm)
                assert norm > tol, txt
                dot = np.dot(cvs[order][i], cvs[order][j])
                norm_i = np.linalg.norm(cvs[order][i])
                norm_j = np.linalg.norm(cvs[order][j])
                txt = 'cv {} and cv {} is not orthogonal, dot={}'\
                      .format(i,j,dot)
                assert abs(dot/(norm_i * norm_j)) < 1 - tol, txt
        return cvs

    def _map_parameters(self, parameters):
        txt = 'Please provide {} parameters'.format(self.num_degrees_of_freedom)
        assert len(parameters) == self.num_degrees_of_freedom, txt
        if self.sum_rules:
            parameters_tmp = []
            n = 0
            for order in sorted(self._constraint_vectors):
                cv = self._constraint_vectors[order]
                params = parameters[n:n + cv.shape[0]]
                n += cv.shape[0]
                parameters_tmp.extend(np.dot(params, cv))
            parameters = parameters_tmp
        return parameters.copy()

    def copy(self):
        return deepcopy(self)
