
from ase.build import bulk
from hiphive import ClusterSpace

atoms = bulk('Si')

cs_short = ClusterSpace(atoms, [4, 4])
cs_long = ClusterSpace(atoms, [6, 6])

# check that the atom_lists are are equal up to cutoff
for a1, a2 in zip(cs_short._atom_list, cs_long._atom_list):
    assert a1 == a2, (a1, a2)

# Check that the clusters for each order are in the same position
j = 0
for i in range(len(cs_long._cluster_list)):
    if j >= len(cs_short._cluster_list):
        break
    cl = cs_long.cluster_list[i]
    cs = cs_short.cluster_list[j]
    o1 = len(cl)
    o2 = len(cs)
    if not o1 == o2:
        continue
    else:
        assert cl == cs, (cl, cs)
        j += 1

# Unneccesary probably but check that the prototype for each orbit are equal
for order in cs_short.cutoffs.keys():
    orbs_short = []
    orbs_long = []
    for orb in cs_short.orbits:
        if orb.order == order:
            orbs_short.append(orb)
    for orb in cs_long.orbits:
        if orb.order == order:
            orbs_long.append(orb)
    for orb_short, orb_long in zip(orbs_short, orbs_long):
        cs = cs_short._cluster_list[orb_short.prototype_index]
        cl = cs_long._cluster_list[orb_long.prototype_index]
        assert cs == cl, (cs, cl)
