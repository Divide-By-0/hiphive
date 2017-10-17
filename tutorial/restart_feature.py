from hiphive import HiPhive, ForceConstantPotential
from ase.build import bulk
from ase.io import read

# Start set up fit job from scratch
print('Set up force constant potential and fit job')
fcp = ForceConstantPotential(bulk('Al'), [6.0])
hp = HiPhive(fcp)
atoms = read('reference-data/training-configurations.xyz', 6)
hp.add_structure(atoms)
hp.save_to_file('Al_restart.hp')
print('Parameters pre-training:\n {}'.format(hp.get_irreducible_parameters()))
hp.train()
print(' Orbits after original setup')
hp.print_orbit_data()
print('Parameters:\n {}'.format(hp.get_irreducible_parameters()))
# End set up fit job from scratch

# Start load fit job from file
del hp
print('\nInitialize from restart file')
hp = HiPhive.load_from_file('Al_restart.hp')
print(' Orbits after restart')
hp.print_orbit_data()
print('Parameters:\n {}'.format(hp.get_irreducible_parameters()))
# End load fit job from file
