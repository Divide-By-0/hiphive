from ase.io import read
from hiphive import StructureContainer
from hiphive import ClusterSpace


# setup
rattled_configs = read('rattled-configurations.xyz@:')

# Second order model
cs = ClusterSpace(rattled_configs[0], [4.0])
sc = StructureContainer(cs, rattled_configs)
sc.train()
sc.save_to_file('sc_model2.pickle')

# Third order model
cs = ClusterSpace(rattled_configs[0], [4.0, 4.0])
sc = StructureContainer(cs, rattled_configs)
sc.train()
sc.save_to_file('sc_model3.pickle')

# Fourth order model
fcp = ClusterSpace(rattled_configs[0], [4.0, 4.0, 4.0])
sc = StructureContainer(cs, rattled_configs)
sc.train()
sc.save_to_file('sc_model4.pickle')
