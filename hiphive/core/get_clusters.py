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

    Returns
    -------
    list of tuples
        a list of clusters where each entry is a tuple of indices,
        which refer to the atoms in the input supercell

    Todo
    ----
    * Check description of `multiplicty`, seems fishy.
    * The term "normal order" is not helpful.
    * The code *must* be commented.
    '''

    logger.info('  Creating neighbor matrices...')
    start = timer()
    nAtoms = len(atoms)
    neighbor_matrices = {}
    neighbor_matrices[1] = np.eye(nAtoms, dtype=bool)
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
        if multiplicity:
            iter_func = it.combinations_with_replacement
        else:
            iter_func = it.combinations
        for tup in iter_func(range(nAtoms), order):
            if tup[0] >= nPrim:
                break
            cutoff_order = len(tup)
            if use_geometrical_order:
                cutoff_order = len(set(tup))
            if np.all(neighbor_matrices[cutoff_order][tup, :][:, tup]):
                cluster_list.append(tup)
    logger.info('  TIME: {:.3f}'.format(timer() - start))
    return cluster_list
