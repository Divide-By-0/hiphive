from ase.io import read
from hiphive import HiPhive
from hiphive import ForceConstantPotential


# setup
rattled_configs = read('rattled-configurations.xyz@:')

# Second order model
fcp = ForceConstantPotential(rattled_configs[0], [4.0])
hp = HiPhive(fcp, rattled_configs)
hp.train()
hp.save_to_file('hp_model2.pickle')

# Third order model
fcp = ForceConstantPotential(rattled_configs[0], [4.0, 4.0])
hp = HiPhive(fcp, rattled_configs)
hp.train()
hp.save_to_file('hp_model3.pickle')

# Fourth order model
fcp = ForceConstantPotential(rattled_configs[0], [4.0, 4.0, 4.0])
hp = HiPhive(fcp, rattled_configs)
hp.train()
hp.save_to_file('hp_model4.pickle')
