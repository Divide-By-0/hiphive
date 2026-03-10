import numpy as np
import pytest
from ase import Atoms

from hiphive.core.clusters import (
    get_clusters, generate_geometrical_clusters,
    create_neighbor_matrices, extend_cluster,
)
from hiphive.core.utilities import BiMap
from hiphive.cutoffs import Cutoffs


@pytest.fixture
def linear_chain():
    """3 atoms in a line at x = 0, 1, 2 Å with pbc=False."""
    return Atoms('Al3', positions=[(0, 0, 0), (1, 0, 0), (2, 0, 0)], pbc=False)


# ---------------------------------------------------------------------------
# create_neighbor_matrices
# ---------------------------------------------------------------------------

def test_neighbor_matrix_short_cutoff(linear_chain):
    """With cutoff=1.5 only adjacent atoms are neighbors."""
    nm, dm = create_neighbor_matrices(linear_chain, cutoff=1.5)
    assert nm[0, 1] and nm[1, 0]
    assert nm[1, 2] and nm[2, 1]
    assert not nm[0, 2] and not nm[2, 0]
    assert nm[0, 0] and nm[1, 1] and nm[2, 2]  # self-neighbors (dist=0)


def test_neighbor_matrix_long_cutoff(linear_chain):
    """With a large cutoff all atoms are neighbors."""
    nm, dm = create_neighbor_matrices(linear_chain, cutoff=10.0)
    assert np.all(nm)


def test_distance_matrix_values(linear_chain):
    """Distance matrix entries match the known geometry and are symmetric."""
    _, dm = create_neighbor_matrices(linear_chain, cutoff=10.0)
    np.testing.assert_allclose(dm[0, 1], 1.0)
    np.testing.assert_allclose(dm[0, 2], 2.0)
    np.testing.assert_allclose(dm[1, 2], 1.0)
    np.testing.assert_allclose(dm, dm.T)


# ---------------------------------------------------------------------------
# extend_cluster
# ---------------------------------------------------------------------------

def test_extend_cluster_same_order():
    """Extending to the same order returns the original cluster."""
    assert extend_cluster((0, 1), 2) == [(0, 1)]


def test_extend_cluster_pair_to_triplet():
    assert set(extend_cluster((0, 1), 3)) == {(0, 0, 1), (0, 1, 1)}


def test_extend_cluster_pair_to_quadruplet():
    assert set(extend_cluster((0, 1), 4)) == {(0, 0, 0, 1), (0, 0, 1, 1), (0, 1, 1, 1)}


def test_extend_cluster_triplet_to_quadruplet():
    assert set(extend_cluster((0, 1, 2), 4)) == {(0, 0, 1, 2), (0, 1, 1, 2), (0, 1, 2, 2)}


def test_extend_cluster_output_is_sorted():
    """All returned clusters are in lexicographic order."""
    for cluster in extend_cluster((0, 2), 4):
        assert list(cluster) == sorted(cluster)


# ---------------------------------------------------------------------------
# generate_geometrical_clusters
# ---------------------------------------------------------------------------

def test_generate_pairs_short_cutoff(linear_chain):
    """With cutoff=1.5 and n_prim=1, only the adjacent pair (0,1) qualifies."""
    clusters, cutoffs = generate_geometrical_clusters(
        linear_chain, n_prim=1, cutoff=1.5, order=2)
    assert clusters == [(0, 1)]
    np.testing.assert_allclose(cutoffs, [1.0])


def test_generate_pairs_long_cutoff(linear_chain):
    """With cutoff=2.5 and n_prim=1, both (0,1) and (0,2) qualify."""
    clusters, _ = generate_geometrical_clusters(
        linear_chain, n_prim=1, cutoff=2.5, order=2)
    assert set(clusters) == {(0, 1), (0, 2)}


def test_generate_triplets_short_cutoff(linear_chain):
    """With cutoff=1.5 no triplet qualifies because atoms 0 and 2 are not neighbors."""
    clusters, _ = generate_geometrical_clusters(
        linear_chain, n_prim=1, cutoff=1.5, order=3)
    assert clusters == []


def test_generate_triplets_long_cutoff(linear_chain):
    """With cutoff=2.5 the only triplet (0,1,2) qualifies."""
    clusters, cutoffs = generate_geometrical_clusters(
        linear_chain, n_prim=1, cutoff=2.5, order=3)
    assert clusters == [(0, 1, 2)]
    # Max pairwise distance in (0,1,2) is dist(0,2) = 2.0
    np.testing.assert_allclose(cutoffs, [2.0])


def test_generate_first_atom_in_prim(linear_chain):
    """Every generated cluster has its first atom inside the primitive cell."""
    for n_prim in [1, 2]:
        clusters, _ = generate_geometrical_clusters(
            linear_chain, n_prim=n_prim, cutoff=10.0, order=2)
        for c in clusters:
            assert c[0] < n_prim


def test_generate_reported_cutoff_is_max_distance(linear_chain):
    """The reported cutoff for each cluster equals its maximum pairwise distance."""
    clusters, reported = generate_geometrical_clusters(
        linear_chain, n_prim=1, cutoff=2.5, order=2)
    _, dm = create_neighbor_matrices(linear_chain, cutoff=2.5)
    for cluster, rc in zip(clusters, reported):
        max_dist = np.max(dm[np.ix_(list(cluster), list(cluster))])
        np.testing.assert_allclose(rc, max_dist)


# ---------------------------------------------------------------------------
# get_clusters
# ---------------------------------------------------------------------------

def test_get_clusters_returns_bimap(linear_chain):
    cluster_list = get_clusters(linear_chain, Cutoffs([[1.5]]), n_prim=1)
    assert isinstance(cluster_list, BiMap)


def test_get_clusters_all_sorted(linear_chain):
    """Every cluster must be in lexicographic order."""
    cluster_list = get_clusters(linear_chain, Cutoffs([[2.5]]), n_prim=1)
    for c in cluster_list:
        assert list(c) == sorted(c), f'Cluster {c} is not sorted'


def test_get_clusters_first_atom_in_prim(linear_chain):
    """The first atom of every cluster is inside the primitive cell."""
    n_prim = 1
    cluster_list = get_clusters(linear_chain, Cutoffs([[2.5]]), n_prim=n_prim)
    for c in cluster_list:
        assert c[0] < n_prim


def test_get_clusters_onsite_clusters_present(linear_chain):
    """On-site clusters (i, i) must be present for every primitive-cell atom."""
    n_prim = 1
    cluster_list = get_clusters(linear_chain, Cutoffs([[1.5]]), n_prim=n_prim)
    for i in range(n_prim):
        assert (i, i) in cluster_list


def test_get_clusters_short_cutoff(linear_chain):
    """With cutoff=1.5: only on-site (0,0) and nearest-neighbour pair (0,1)."""
    cluster_list = get_clusters(linear_chain, Cutoffs([[1.5]]), n_prim=1)
    clusters = list(cluster_list)
    assert (0, 0) in clusters
    assert (0, 1) in clusters
    assert (0, 2) not in clusters
    assert len(clusters) == 2


def test_get_clusters_long_cutoff(linear_chain):
    """With cutoff=2.5: on-site plus both pair clusters are included."""
    cluster_list = get_clusters(linear_chain, Cutoffs([[2.5]]), n_prim=1)
    clusters = list(cluster_list)
    assert (0, 0) in clusters
    assert (0, 1) in clusters
    assert (0, 2) in clusters
    assert len(clusters) == 3


def test_get_clusters_unique(linear_chain):
    """No duplicate clusters."""
    cluster_list = get_clusters(linear_chain, Cutoffs([[2.5]]), n_prim=1)
    clusters = list(cluster_list)
    assert len(clusters) == len(set(clusters))


def test_get_clusters_third_order(linear_chain):
    """Third-order clusters are generated when a third-order cutoff is provided."""
    # Cutoffs([[pair_cutoff, triplet_cutoff]]) -> nbody=2, order=2 and order=3
    cluster_list = get_clusters(linear_chain, Cutoffs([[2.5, 2.5]]), n_prim=1)
    clusters = list(cluster_list)
    orders = [len(c) for c in clusters]
    assert 3 in orders  # at least one third-order cluster
    # The only 2-body triplet with cutoff 2.5 is (0,0,1), (0,0,2), (0,1,1), (0,1,2), (0,2,2)
    for c in clusters:
        if len(c) == 3:
            assert list(c) == sorted(c)
