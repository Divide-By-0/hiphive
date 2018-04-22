import itertools
import ase
from ase.build import bulk
from ase.neighborlist import NeighborList
import numpy as np
import spglib
import itertools

def find_geometrical_center(positions):
    '''Return geometrical center of a point cloud.

    Parameters
    ----------
    positions : ndarray
        Positions of points in cloud. N-by-3

    Returns
    -------
    ndarray
        The geometrical center
    '''
    return np.mean(positions, axis=0)


def get_shells(positions):
    '''Sort positions based on distance from origin.

    Parameters
    ----------
    positions : ndarray
        Positions of points in cloud

    The function will raise an exception if a point is within the tolerance
    of one point in the shell but not all. That is the width of the shell
    must be smaller than the tolerance, which should be smaller than the
    separation of the shells.

    Returns
    -------
    tuple of list of floats, list of list of ints
        The first element represents the mean radius of the shell
        while the second element is the grouping of the points for
        each radius. Sorted on radius.
    '''

    radii = np.array([np.linalg.norm(p) for p in positions])
    groups = []
    for i, r in enumerate(radii):
        for group in groups:
            matches = np.isclose(radii[group], r)
            if np.all(matches):
                group.append(i)
                break
            elif np.any(matches):
                raise Exception('Inconsitent binning!')
        else:
            groups.append([i])

    mean_radii = np.array([np.mean(radii[group]) for group in groups])
    
    argsort = np.argsort(mean_radii)
    mean_radii = mean_radii[argsort]
    groups = [groups[i] for i in argsort]
    return mean_radii, groups


def kabsch(P, Q):
    '''Return the optimal rotation matrix connecting two paired sets of
    points according to the algorithm by Kabsch (see
    https://en.wikipedia.org/wiki/Kabsch_algorithm).

    Also see :func:`wahba`

    Parameters
    ----------
    P : ndarray
        first set of points
    Q : ndarray
        second set of points

    Returns
    -------
    ndarray
        rotation matrix
    '''
    A = np.dot(P.T, Q)
    V, S, W_T = np.linalg.svd(A)
    d = np.linalg.det(np.dot(W_T.T, V.T))
    det_mat = np.diag((1, 1, d))
    U = np.linalg.multi_dot((W_T.T, det_mat, V.T))
    return U


def wahba(v, w, a=None):
    '''Return the optimal rotation matrix connecting two paired sets of
    points according to the SVD based algorithm that solves the Wahba
    problem (see https://en.wikipedia.org/wiki/Wahba%27s_problem).

    Also see :func:`kabsch`

    Parameters
    ----------
    v : ndarray
        first set of points
    w : ndarray
        second set of points
    a : ndarray
        n optional set of weights for each point

    Returns
    -------
    ndarray
        rotation matrix
    '''
    if a is None:
        a = np.ones(len(v))
    B = np.zeros((3,3))
    for ai, vi, wi in zip(a, v, w):
        B += ai * np.outer(wi,vi)
    #B = np.einsum(a, [0], w, [0, 1], v, [0, 2])
    U, S, V_T = np.linalg.svd(B)
    M_33 = np.linalg.det(U) * np.linalg.det(V_T.T)
    M = np.diag([1, 1, M_33])
    R = np.linalg.multi_dot((U, M, V_T))
    return R


def array_in_list(array, list_of_arrays):
    '''Checks if numpy ndarray is in list

    Parameters
    ----------
    array : ndarray
        The array to find in list
    list_of_arrays : list of ndarrays
        Must contain arrays of same shape
    '''

    for comp_array in list_of_arrays:
        if np.allclose(array, comp_array):
            return True
    return False


def structures_equal(pos1, num1, pos2, num2):
    '''Compares two structures based in positions and element type.

    The input must be sanity checked elswhere.

    Parameters
    ----------
    pos1 : ndarray
        Positions of the first structure
    num1 : ndarray
        Numbers of the first structure
    pos2 : ndarray
        Positions of the second structure
    num2 : ndarray
        Numbers of the second structure
    '''

    if not len(pos1) == len(pos2): return False
    if not sorted(num1) == sorted(num2): return False

    argsort = [None] * length

    for i1, (p1, n1) in enumerate(zip(pos1, num1)):
        for i2, (p2, n2) in enumerate(zip(pos2, num2)):
            if n1 == n2 and np.allclose(p1, p2):
                argsort[i2] = i1
                break
        else:
            return False
    return argsort

def basic_check(pos, num, pos2, num2):
    assert len(pos) == len(num)
    assert len(pos2) == len(num2)
    
    if len(pos) != len(pos2):
        return False

    if sorted(num) != sorted(num2):
        return False

    return True


def get_permutation(pos1, num1, pos2, num2):
    permutation = []

    for p2, n2 in zip(pos2, num2):
        for i, (p1, n1) in enumerate(zip(pos1, num1)):
            if n1 == n2 and np.allclose(p1, p2):
                permutation.append(i)
                break
        else:
            return False
    return permutation


def check_sites(cluster1, cluster2, sites):
    if sorted(sites[cluster1]) != sorted(sites[cluster2]):
        return False
    return True

def check_distances(cluster1, cluster2, dm):
    d1 = dm[:,cluster1][cluster1,:].flatten()
    d2 = dm[:,cluster2][cluster2,:].flatten()
    if np.allclose(sorted(d1), sorted(d2)):
        return True
    return False

def check_shells(pos, num, pos2, num2):
    
    num = np.array(num, dtype=int)
    num2 = np.array(num2, dtype=int)
    
    radii, shells = get_shells(pos)
    radii2, shells2 = get_shells(pos2)
    if len(radii) != len(radii2):
        return False
    for r, shell, r2, shell2 in zip(radii, shells, radii2, shells2):
        if not np.isclose(r, r2):
            return False
        if len(shell) != len(shell2):
            return False
        if sorted(num[shell]) != sorted(num2[shell2]):
            return False
    return True

#def check_with_spglib(rot_list, atoms, atol=None, rtol=None):
#    tols = {}
#    if atol is not None:
#        tols['atol'] = atol
#    if rtol is not None:
#        tols['rtol'] = rtol
#    spgrot = spglib.get_symmetry_dataset(atoms)['rotations']
#    c_T = atoms.cell.T
#    c_T_inv = np.linalg.inv(c_T)
#    spgrot = [np.linalg.multi_dot((c_T, R, c_T_inv)) for R in spgrot]
#    for i, R in enumerate(rot_list):                             
#        for R2 in spgrot:
#            if np.allclose(R,R2, **tols):
#                break
#        else:
#            print('Rotation {} not in spglib'.format(i))
#    for i, R in enumerate(spgrot):                                              
#        for R2 in rot_list:
#            if np.allclose(R,R2, **kwargs):
#                break
#        else:
#            print('Rotation {} not found in spglib'.format(i))

def get_neighbor_list(atoms, cutoff):
    nl = NeighborList(bothways=True, cutoffs=[cutoff / 2] * len(atoms),
                      self_interaction=True, skin=0)
    nl.build(atoms)
    return nl

def get_distance_matrix(atoms):
    M = np.zeros([len(atoms)] * 2)
    for a1 in atoms:
        for a2 in atoms:
            M[a1.index, a2.index] = np.linalg.norm(a1.position - a2.position)
    return M

def get_neighbors(atoms, indices, nl):
    neighbors = set()
    for i in indices:
        neighbors.update(set(nl.get_neighbors(i)[0]))
    return neighbors

def categorize_atoms(atoms, nl):
    positions = np.array(atoms.positions, dtype=float)
    numbers = np.array(atoms.numbers, dtype=int)
    neighborhoods = []
    sites = []
    for atom in atoms:
        neighbors = list(get_neighbors(atoms, [atom.index], nl))
        pos = positions[neighbors, :]
        num = numbers[neighbors]
        pos -= atom.position
        for site, (pos2, num2) in enumerate(neighborhoods):
            if not sorted(num) == sorted(num2):
                continue
            if not check_shells(pos, num, pos2, num2):
                continue
            if is_equivalent(pos, num, pos2, num2):
                sites.append(site)
                break
        else:
            sites.append(len(neighborhoods))
            neighborhoods.append((pos, num))
    sites = np.array(sites, dtype=int)
    return sites



def is_orthonormal(R):
    return np.linalg.norm(np.dot(R, R.T) - np.eye(3)) < 1e-12


def generate_three_points(pos):
    nAtoms = len(pos)
    for perm in itertools.permutations(range(nAtoms), r=3):
        points = pos[perm, :].T
        if abs(np.linalg.det(points)) > 1e-12:
            yield points


def generate_rotations(pos, num, pos2, num2):

    pos = pos - find_geometrical_center(pos)
    pos2 = pos2 - find_geometrical_center(pos2)

    P1 = next(generate_three_points(pos))

    for P2 in generate_three_points(pos2):

        R = np.linalg.solve(P2.T, P1.T)

        if not is_orthonormal(R):
            continue

        rot_pos = np.dot(R, pos.T).T
        if not structures_equal(rot_pos, num, pos2, num2):
            continue

        yield R

def get_rotations(pos, num, pos2, num2):
    return set((R for R in generate_rotations(pos, num, pos2, num2)))


def is_equivalent(pos, num, pos2, num2):
    return next(generate_rotations(pos, num, pos2, num2), None) is not None







#def get_rot_shells(pos, num, pos2, num2, return_one=False, use_shells=False, atol=None, rtol=None):
#
#    tol = 1e-12
#
#    radii, shells = get_shells(pos)
#    radii2, shells2 = get_shells(pos2)
#    R_list = []
#    for shell_num, (r, shell, r2, shell2) in \
#            enumerate(zip(radii, shells, radii2, shells2)):
#
#        for n in set(num[shell]):
#            sub_shell = [i for i in shell if num[i] == n]
#            sub_shell2 = [i for i in shell2 if num2[i] == n]
#
#            sub_shell_pos = pos[sub_shell]
#            sub_shell_pos2 = pos2[sub_shell2]
#            
#            nAtoms = len(sub_shell)
#
#            if len(sub_shell) < 3:
#                # TODO: Fix this
#                continue
#
#            for perm in itertools.permutations(range(nAtoms), r=3):
#                P1 = sub_shell_pos[list(perm)].T
#                if abs(np.linalg.det(P1)) > tol:
#                    break
#            for perm in itertools.permutations(range(nAtoms), r=3):
#                P2 = sub_shell_pos2[list(perm)].T
#                if not abs(np.linalg.det(P2)) > tol:
#                    continue
#
#                R = np.linalg.solve(P2.T, P1.T)
#
#                if np.linalg.norm(np.dot(R, R.T) - np.eye(3)) > tol:
#                    continue
#                rot_pos = np.dot(R, pos.T).T
#                if not structures_equal(rot_pos, num, pos2, num2, tol):
#                    continue
#                if not array_in_list(R, R_list):
#                    if return_one:
#                        return [R]
#                    R_list.append(R)
#    return R_list

class Orbit:
    def __init__(self):
        self.neighborhood = []
        self.prototype = None
        self.clusters = []
        self.rotations = []
        self.permutations = []
        self.eigensymmetries = []


def generate_clusters(atoms, nl, order):
    clusters = []
    for cluster in itertools.combinations(range(len(atoms)), r=order):
        intersection = set(nl.get_neighbors(cluster[0])[0])
        for i in cluster[1:]:
            intersection = set.intersection(intersection, set(nl.get_neighbors(i)[0]))
        if set(cluster).issubset(intersection):
            clusters.append(cluster)
    return clusters
            

class Orbit:
    def __init__(self):
        self.neighborhood = []
        self.prototype = None
        self.clusters = []
        self.rotations = []
        self.eigensymmetries = []

def categorize_clusters_1(atoms, clusters, nl):

    orbits = []

    for cluster_index, cluster in enumerate(clusters):

        neighborhood = get_neighborhood(atoms, cluster, nl)

        neighborhood_positions = atoms.positions[neighborhood]
        neighborhood_numbers = atoms.numbers[neighborhood]
        neighborhood_center = find_geometrical_center(neighborhood_positions)
        neighborhood_centered_positions = \
                neighborhood_positions - neighborhood_center

        cluster_positions = atoms.positions[cluster]
        cluster_numbers = atoms.numbers[cluster]
        cluster_center = find_geometrical_center(cluster_positions)
        cluster_centered_positions = cluster_positions - cluster_center

        for orbit in orbits:

            prototype_cluster = clusters[orbit.prototype]

            orbit_positions = atoms.positions[orbit.neighborhood]
            orbit_number = atoms.numbers[orbit.neighborhood]
            orbit_center = find_geometrical_center(orbit_positions)
            orbit_centered_positions = orbit_positions - orbit_center

            prototype_positions = atoms.positions[prototype_cluster]
            prototype_numbers = atoms.numbers[prototype_cluster]
            prototype_center = find_geometrical_center(prototype_positions)
            prototype_centered_positions = \
                    prototype_positions - prototype_center


            args = [orbit_positions - prototype_center
                    orbit_numbers,
                    neighborhood_positions - cluster_center,
                    neighborhood_numbers]

            for R in generate_rotations(*args):

                pos1 = prototype_positions - prototype_center
                pos1 = np.dot(R, pos1.T).T
                num1 = prototype_numbers

                pos2 = cluster_positions - cluster_center
                num2 = cluster_numbers

                permutation = []
                for p2, n2 in zip(pos2, num2):
                    for i, (p1, n1) in enumerate(zip(pos1, num1)):
                        if n1 == n2 and np.allclose(p1, p2):
                            permutation.append(i)
                            break
                    else:  # Found no match
                        # Try new rotation
                        break
                else:  # Found match for all
                    # Add cluster to orbit and try new cluster
                    break
            else:  # No rotation matched
                # Try new orbit
                continue
            break  # Try new cluster since we found matching orbit

        else:  # No orbit matched
            orb = Orbit()
            orb.neighborhood = neighborhood
            orb.prototype = cluster_index
            orbits.append(orb)

    for orb in orbits:


    return orbits


def categorize_clusters_2(atoms, clusters, nl):

    orbits = []
    positions = np.array(atoms.positions, dtype=float)
    numbers = np.array(atoms.numbers, dtype=int)

    for cluster_index, cluster in enumerate(clusters):
        print(cluster_index,'/',len(clusters),end='\r',flush=True)

        neighborhood = list(get_neighbors(atoms, cluster, nl))

        pos1 = positions[neighborhood, :]
        pos1 -= find_geometrical_center(positions[cluster, :])
        num1 = numbers[neighborhood]

        permutation = False
        for orbit in orbits:

            prototype = clusters[orbit.prototype]
            pos2 = positions[orbit.neighborhood, :]
            pos2 -= find_geometrical_center(positions[prototype, :])
            num2 = numbers[orbit.neighborhood]

            pos1_tmp = positions[cluster, :]
            pos1_tmp -= find_geometrical_center(pos1_tmp)
            num1_tmp = numbers[list(cluster)]

            pos2_tmp = positions[prototype, :]
            pos2_tmp -= find_geometrical_center(pos2_tmp)
            num2_tmp = numbers[list(prototype)]

            permutation = False

            for R in generate_rotations(pos2, num2, pos1, num1):
                pos2_tmp_rotated = np.dot(R, pos2_tmp.T).T

                permutation = structures_equal(pos2_tmp_rotated, num2_tmp,
                                               pos1_tmp, num1_tmp)
                if permutation is False:
                    continue
                else:
                    break
            if permutation is False:
                continue
            else:
                break
        if permutation is False:
            orbit = Orbit()
            orbit.neighborhood = neighborhood
            orbit.prototype = cluster_index
            orbits.append(orbit)
        else:
            orbit.clusters.append(cluster_index)
            orbit.rotations.append(R)
            orbit.permutations.append(permutation)
    return orbits
