from ase.build import bulk
from hiphive import ClusterSpace
from hiphive.core import core_config


def get_eigentensors(cs):
    orb_data = cs.get_orbit_data()

    sorted_orbs = []
    for orb in sorted(orb_data, key=lambda orb: (orb['order'], orb['radius'])):
        orb_tmp = {key: orb[key] for key in ['order', 'radius', 'eigentensors']}
        sorted_orbs.append(orb_tmp)
    return sorted_orbs

cutoffs = [6.0]
prim = bulk('Ti', 'hcp')


core_config.eigentensor_compress_before_solve = None
cs = ClusterSpace(prim, cutoffs)
orbs = get_eigentensors(cs)
print(orbs[0])
