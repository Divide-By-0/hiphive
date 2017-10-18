from hiphive import HiPhive, ForceConstantPotential
from ase.build import bulk
from ase.io import read

print('Set up force constant potential and fit job')
fcp = ForceConstantPotential(bulk('Al'), [6.0])
hp = HiPhive(fcp)
for k in range(6, 11):
    atoms = read('reference-data/training-configurations.xyz', k)
    hp.add_structure(atoms)
# End setup

# Start training 1
print('\nSplit training and validation set')
hp.train(training_structures=[0, 1, 2], validation_structures=[3, 4])
hp.print_orbit_data()
# End training 1

# Start training 2
print('\nUse fraction of training set')
hp.train(training_structures=[0, 1, 2], training_fraction=0.2,
         validation_structures=[3, 4],
         seed=42)
hp.print_orbit_data()
# End training 2
