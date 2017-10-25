from hiphive.core.get_clusters import get_clusters

def debug_fcm_clusters(fcm):
    atoms = fcm.super_cell
    cutoffs = fcm.cutoffs
    fcm_cluster_list = fcm.cluster_list
    debug_cluster_list = get_clusters(atoms, cutoffs, len(atoms))
    assert len(fcm_cluster_list) == len(debug_cluster_list), \
            (len(fcm_cluster_list), len(debug_cluster_list))
    for i, c_fcm in enumerate(fcm_cluster_list):
        if c_fcm not in debug_cluster_list:
            assert False, str(c_fcm) + ' not in debug list'
        for j, c_fcm2 in enumerate(fcm_cluster_list):
            if i==j:
                continue
            assert c_fcm != c_fcm2, (i,j)
    print('All clusters seem to be found!')


