'''
Basic example showing how some simple cluster analaysis can be carried out
for an atoms object.
'''

from collections import Counter
from ase.build import bulk
from hiphive import ClusterSpace

from hiphive.io.logging import hiphive_logger
hiphive_logger.setLevel(0)

# setup
cutoffs = [5.0, 5.0]
atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat(4)
cs = ClusterSpace(atoms, cutoffs)

# get data
orbit_data = cs.get_orbit_data()

# remove self interaction terms
orbit_data_new = []
for orb in orbit_data:
    if orb['order'] == orb['geometrical order']:
        orbit_data_new.append(orb)

# count orbits for each order
orbit_counts = Counter([orb['order'] for orb in orbit_data_new])
for order, counts in orbit_counts.items():
    print('Order {}, number of orbits {}'.format(order, counts))
