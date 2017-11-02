from hiphive.core.cluster_list import ClusterList
import numpy as np
from ase.neighborlist import NeighborList
import itertools as it
from hiphive.io.logging import hiphive_logger
from timeit import default_timer as timer

logger = hiphive_logger.getChild('get_clusters')


def get_clusters(atoms, cutoffs, nPrim, multiplicity=True,
                 use_geometrical_order=False):
    '''Generate a list of all clusters in the atoms object which includes the
    center atoms with positions within the cell metric. The cutoff determines
    up to which order and range clusters should be generated.

    Parameters
    ----------
    atoms : ASE Atoms object
        can be a general atoms object but must have pbc=False.
    cutoffs : dict
        the keys specify the order while the values specify the cutoff radii
    multiplicity : bool
        includes clusters where same atom appears more than once
    geometrical_order : bool
        specifies if the geometrical order should be used as cutoff_order,
        otherwise the normal order of the cluster is used

    With multiplicity set to True clusters like [0,0] and [3,3,4] etc will be
    generated. This is useful when doing force constants but not so much for 
    cluster expansions.

    The geometrical order is the total number of different atoms in the 
    cluster. [0,0,1] would have geometrical order 2 and [1,2,3,4] would have
    order 4. If the key word is True the cutoff criteria will be based on the
    geometrical order of the cluster. This is based on the observation that many
    body interactions decrease fast with cutoff but anharmonic interactions can
    be quite long ranged.

    Returns
    -------
    list of tuples
        a list of clusters where each entry is a tuple of indices,
        which refer to the atoms in the input supercell
    '''

    logger.info('  Creating neighbor matrices...')
    start = timer()
    nAtoms = len(atoms)
    # We will create one neighbor matrix for each order
    neighbor_matrices = {}
    # The interaction for first order are of course the eye
    neighbor_matrices[1] = np.eye(nAtoms, dtype=bool)
    # Create one neighbor matrix for each order
    for order, cutoff in cutoffs.items():
        nl = NeighborList([cutoff / 2] * nAtoms, skin=0, bothways=True)
        nl.build(atoms)
        neighbor_matrix = np.zeros((nAtoms, nAtoms), dtype=bool)
        for i in range(nAtoms):
            indices, _ = nl.get_neighbors(i)
            neighbor_matrix[i, indices] = True
        neighbor_matrices[order] = neighbor_matrix
    logger.info('  TIME: {:.3f}'.format(timer() - start))
    logger.info('  Generating clusters...')
    start = timer()
    cluster_list = ClusterList()
    for order in cutoffs.keys():
        # If multiplicity is True draw with replacement
        if multiplicity:
            iter_func = it.combinations_with_replacement
        else:
            iter_func = it.combinations
        # Generate tuples which are proposals for a cluster. They will be
        # generated lexicographic order which will ensure uniqueness
        for tup in iter_func(range(nAtoms), order):
            # If the first atom is not one of the atoms in the center no tup
            # after this will contain any either. This is because the firs
            # nPrim atoms in the atoms obj belong to the center cell
            if tup[0] >= nPrim:
                break # continue to the next order
            # This is the normal use case
            cutoff_order = len(tup)
            # See the corresponding kw
            if use_geometrical_order:
                cutoff_order = len(set(tup))
            # Check the tup agains the corresponding neighbor matrix and deduce
            # if the tup is a valid cluster
            if np.all(neighbor_matrices[cutoff_order][tup, :][:, tup]):
                cluster_list.append(tup)
    logger.info('  TIME: {:.3f}'.format(timer() - start))
    return cluster_list
