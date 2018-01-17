from ase.io import read
from hiphive import StructureContainer
from hiphive import ClusterSpace


# setup
rattled_configs = read('rattled-configurations.xyz@:')

# Second order model
cs = ClusterSpace(rattled_configs[0], [4.0])
sc = StructureContainer(cs, rattled_configs)
sc.save_to_file('sc2.pickle')

# Third order model
cs = ClusterSpace(rattled_configs[0], [4.0, 4.0])
sc = StructureContainer(cs, rattled_configs)
sc.save_to_file('sc3.pickle')

# Fourth order model
cs = ClusterSpace(rattled_configs[0], [4.0, 4.0, 4.0])
sc = StructureContainer(cs, rattled_configs)
sc.save_to_file('sc4.pickle')
