from hiphive.core.get_clusters import get_clusters
import hiphive
from hiphive.core.force_constant_model import ForceConstantModel
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np
from matplotlib import pyplot as plt

def debug_fcm_clusters(fcm, atoms, cutoffs):
    fcm_cluster_list = fcm.cluster_list
    debug_cluster_list = get_clusters(atoms, cutoffs, len(atoms))
#    assert len(fcm_cluster_list) == len(debug_cluster_list), \
#            (len(fcm_cluster_list), len(debug_cluster_list))
    for i, c_fcm in enumerate(fcm_cluster_list):
        c_fcm = sorted(c_fcm)
        if c_fcm not in debug_cluster_list:
            assert False, str(c_fcm) + ' not in debug list'
        for j, c_fcm2 in enumerate(fcm_cluster_list):
            c_fcm2 = sorted(c_fcm2)
            if i==j:
                continue
            assert c_fcm != c_fcm2, (i,j)
    print('All clusters seem to be found!')

def simple_test():
    prim = bulk('Al')
    cs=hiphive.ClusterSpace(prim, [5,5])
    atoms = bulk('Al', cubic=True).repeat(3)
    fcm=ForceConstantModel(atoms=atoms, cs=cs)
    atoms.calc = EMT()
    pos = atoms.positions.copy()
    atoms.rattle(0.01)
    disps = atoms.positions - pos
    F = atoms.get_forces().flatten()
    M = fcm.compute_fit_matrix(disps)
    a = np.linalg.lstsq(M, F)[0]
    plt.plot(F, np.dot(M, a), '.')
    plt.savefig('test.pdf')

