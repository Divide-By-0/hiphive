import numpy as np
import itertools as it
import spglib as spg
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

logger = hiphive_logger.getChild('fcp')


class ForceConstantPotential:
    '''This class provides functionality for instantiating force constant
    potential (FCP) objects.

    Attributes
    ----------
    prototype_struture : ASE Atoms object
        prototype structure; usually this is a primitive structure
    cutoffs : list
        cutoff radii for different orders starting with second order
    symprec : float
        numerical precision that will be used for analyzing the symmetry (this
        parameter will be forwarded to
        `spglib <https://atztogo.github.io/spglib/>`_)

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

    def __init__(self, prototype_structure, cutoffs, symprec=1e-5):
        logger.info('Initialize force constant potential...')
        logger.info('Symprec: {}'.format(symprec))
        logger.info('Cutoffs: {}'.format(cutoffs))
        logger.info('Prototype: {}'.format(prototype_structure))
        self._symprec = symprec
        self.prototype_structure = prototype_structure
        for i in range(len(cutoffs) - 1):
            assert cutoffs[i] >= cutoffs[i + 1]
        self.cutoffs = {order + 2: cutoff for order, cutoff in
                        enumerate(cutoffs)}
        self.atom_list = AtomList()
        self.cluster_list = None
        self.rotation_matrices = []
        self.translation_vectors = []
        self.permutations = []
        self.prim = None
        self._spacegroup = None
        self.orbits = []
        self._build()

    @property
    def symprec(self):
        return self._symprec

    @property
    def spacegroup(self):
        return self._spacegroup

    def get_data(self):
        '''Retrieve detailed information about the force constant potential.

        Returns
        -------
        list
            a list of dictionaries, each of which represents one orbit and
            contains information concerning e.g.,

            * the index of the orbit (`index`)
            * the number of :term:`orientation families <orientation family>`
              (`number of ofs`)
            * the prototypical cluster (`prototype index`, `prototype`)
            * the parameters (`parameters`)
            * the order of the force constant (`order`)
            * the geometric size of the cluster (`size`)

        Todo
        ----
        Include atomic types in orbit
        '''
        R_cart = []
        for R in self.rotation_matrices:
            R_cart.append(np.linalg.inv(
                          np.dot(np.dot(self.prim.cell.T, R),
                                 np.linalg.inv(self.prim.cell.T))))
        data = []
        p = 0
        for orbit_index, orbit in enumerate(self.orbits):
            order = orbit.order
            d = {}
            d['index'] = orbit_index
            d['number of ofs'] = len(orbit.orientation_families)
            d['prototype index'] = orbit.prototype_index
            d['prototype'] = self.cluster_list[orbit.prototype_index]
            d['parameter indices'] = np.arange(p, p + len(orbit.parameters))\
                                       .tolist()
            p += len(orbit.parameters)
            d['parameters'] = orbit.parameters
            d['order'] = order
            d['size'] = orbit.size
            d['maximum distance'] = orbit.maximum_distance
            d['geometrical order'] = len(set(d['prototype']))
            d['eigentensors'] = []
            fc = np.zeros((3,) * order)
            for et, a in zip(orbit.eigentensors, orbit.parameters):
                fc += et*a
                d['eigentensors'].append(et)
            d['fc'] = fc
            data.append(d)
        return data

    def get_eigentensors(self, cluster, return_orbit_index=False):
        '''Return the eigentensors associated with a certain cluster.

        Parameters
        ----------
        cluster : list
            indices of atoms forming a cluster
        return_orbit_index : bool
            if True the method will return a tuple of two the second value of
            which represents the index of the orbit the cluster belongs to

        Returns
        -------
        list or list, int
            eigentensors associated with cluster and optionally the orbit
            index

        Todo
        ----
        * Describe what this method does in the docstring.
        * The code *must* be commented.
        '''
        order = len(cluster)
        argsort = np.argsort(cluster).tolist()
        inv_argsort = np.argsort(argsort).tolist()
        sorted_cluster = sorted(cluster)
        try:
            sorted_cluster_index = self.cluster_list.index(sorted_cluster)
        except ValueError:
            if return_orbit_index:
                return np.zeros((3,) * order), None
            else:
                return np.zeros((3,) * order)
        for orbit_index, orbit in enumerate(self.orbits):
            for orientation_family in orbit.orientation_families:
                try:
                    of_index = orientation_family.cluster_indices.index(
                        sorted_cluster_index)
                except ValueError:
                    continue
                ets = []
                R = self.rotation_matrices[orientation_family.symmetry_index]
                R_inv = np.linalg.inv(np.dot(np.dot(self.prim.cell.T, R),
                                             np.linalg.inv(self.prim.cell.T)))
                p = self.permutations[orientation_family.
                                      permutation_indices[of_index]]
                for et in orbit.eigentensors:
                    tensor_list = [et, list(range(order))]
                    for i in range(order):
                        tensor_list.append(R_inv)
                        tensor_list.append([i, order + i])
                    et = np.einsum(*tensor_list)
                    et = et.transpose(p)
                    et = et.transpose(inv_argsort)
                    ets.append(et)
                if return_orbit_index:
                    return ets, orbit_index
                else:
                    return ets
        if return_orbit_index:
            return np.zeros((3,) * order), None
        else:
            return np.zeros((3,) * order)

    def _build(self):
        '''This method builds the force constant potential

        The steps are
        1. Populate the permutation list
        2. Find the primitive cell
        3. Find the neighborhood
        4. Find all possible clusters
        5. Get all symmetries with spglib
        6. Categorize the orbits

        Todo
        ----
        * Describe what this method does (docstring).
        * The code *must* be commented.
        '''
        logger.info('Building force constant potential...')
        logger.info('Populating permutation list...')
        for order in self.cutoffs.keys():
            for perm in it.permutations(range(order)):
                self.permutations.append(list(perm))

        logger.info('Finding primitive cell...')
        start = timer()
        spgPrim = spg.standardize_cell(self.prototype_structure,
                                       no_idealize=True, to_primitive=True,
                                       symprec=self.symprec)
        logger.info('TIME: {:.3f}'.format(timer() - start))

        if np.any(spgPrim[1] > 0.99):
            logger.warning('Found basis close to 1:\n'
                           ' {}'.format(str(spgPrim[1])))
            logger.warning('Wrapping to:\n'
                           ' {}'.format(str(spgPrim[1].round(8) % 1)))

        self.prim = Atoms(cell=spgPrim[0],
                          scaled_positions=spgPrim[1].round(8) % 1,
                          numbers=spgPrim[2], pbc=True)
        self._spacegroup = spg.get_spacegroup(self.prim)

        logger.info('Spacegroup: {}'.format(self._spacegroup))
        logger.info('Cell:\n{}'.format(self.prim.cell))
        logger.info('Basis: {}'.format(self.prim.basis))
        logger.info('Numbers: {}'.format(self.prim.numbers))

        for i in range(len(self.prim)):
            self.atom_list.append(Atom(i, [0, 0, 0]))

        logger.info('Finding neighbors...')
        start = timer()
        nl = NeighborList(
            cutoffs=[max(self.cutoffs.values()) / 2] * len(self.prim),
            skin=0, self_interaction=True, bothways=True)
        nl.build(self.prim)
        for i in range(len(self.prim)):
            for index, offset in zip(*nl.get_neighbors(i)):
                atom = Atom(index, offset)
                if atom not in self.atom_list:
                    self.atom_list.append(atom)
        # Do an extra run to see if near a new shell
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
        orbits_to_drop = []
        for orbit_index, orbit in enumerate(self.orbits):
            print(orbit_index + 1, '/', len(self.orbits), end='\r', flush=True)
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
            if not np.any(ets[0]):
                orbits_to_drop.append(orbit_index)
            orbit.parameters = [0] * len(ets)
        reduced_orbits = []
        for i in range(len(self.orbits)):
            if i in orbits_to_drop:
                cluster = self.cluster_list[self.orbits[i].prototype_index]
                logger.info('  Dropping orbit {}: {}. Keeping clusters'.
                            format(i, cluster))
            else:
                reduced_orbits.append(self.orbits[i])
        self.orbits = reduced_orbits
        logger.info('TIME: {:.3f}'.format(timer() - start))

        nParams = 0
        for orbit in self.orbits:
            nParams += len(orbit.parameters)
        logger.info('Found {} eigentensors'.format(nParams))

    def get_sum_rule_constraint_matrices(self):
        '''Return the constraint matrices needed for imposing the
        (acoustic=translational) sum rule.

        Returns
        -------
        dict
            dictionary of constraint matrices, where the key is the order of
            the respective force constants objects

        Todo
        ----
        * Clean up the code.
        * The code *must* be commented.
        '''
        logger.info('Precomputing eigentensors...')
        start = timer()
        R_cart = []
        for R in self.rotation_matrices:
            R_cart.append(np.linalg.inv(np.dot(np.dot(self.prim.cell.T, R),
                                        np.linalg.inv(self.prim.cell.T))))
        lookup = {}
        for orbit_index, orbit in enumerate(self.orbits):
            print(orbit_index + 1, '/', len(self.orbits), end='\r', flush=True)
            for of in orbit.orientation_families:
                R = R_cart[of.symmetry_index]
                of.eigentensors = []
                for et in orbit.eigentensors:
                    rotated_et = et.copy()
                    for i in range(orbit.order):
                        rotated_et = np.tensordot(rotated_et, R,
                                                  axes=((0,), (0,)))
                    of.eigentensors.append(rotated_et)
                for cluster_index, perm_index in zip(of.cluster_indices,
                                                     of.permutation_indices):
                    cluster = self.cluster_list[cluster_index]
                    perm = self.permutations[perm_index]
                    lookup[tuple(cluster)] = [et.transpose(perm) for et in
                                              of.eigentensors], orbit_index
        logger.info('TIME: {:.3f}'.format(timer() - start))

        logger.info('Finding irreducible parameters...')
        start = timer()
        previous_order = 2
        for orbit in self.orbits:
            assert orbit.order >= previous_order
            previous_order = orbit.order

        params = {}
        for orbit_index, orbit in enumerate(self.orbits):
            order = orbit.order
            if order not in params:
                params[order] = {}
                nParams = 0
            nParams_in_orbit = len(orbit.parameters)
            params[order][orbit_index] = \
                list(range(nParams, nParams + nParams_in_orbit))
            nParams += nParams_in_orbit

        M = {}
#        lc = np.zeros((3, 3, 3))
#        lc[0, 1, 2] = lc[1, 2, 0] = lc[2, 0, 1] = 1
#        lc[0, 2, 1] = lc[2, 1, 0] = lc[1, 0, 2] = -1
#        pos = [np.dot(spos, self.prim.cell)
#               for spos in (atom_to_spos(atom, self.prim.basis)
#                            for atom in self.atom_list)]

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
                print(cluster_index + 1, '/', len(self.cluster_list),
                      'order', order, end='\r', flush=True)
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
                M[order] = np.vstack((M[order], M_tmp))
                M[order] = lu(M[order], permute_l=True)[1]
        self.sum_rule_constraint_matrices = M
        logger.info('TIME: {:.3f}'.format(timer() - start))
        return M
