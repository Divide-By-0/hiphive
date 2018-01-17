'''
Construct a ForceConstantPotential from training data generated previously.

Runs in approximately 100 seconds on an Intel Core i5-4670K CPU.
'''
from ase.io import read
from hiphive import ClusterSpace, StructureContainer, ForceConstantPotential
from hiphive.fitting import Optimizer

# parameters
cutoffs = [5.0, 4.0, 4.0]

# read structures containing displacements and forces
structures = read('structures/rattled_structures.extxyz@:')

# set up cluster space
cs = ClusterSpace(structures[0], cutoffs)
sc = StructureContainer(cs)
for structure in structures:
    sc.add_structure(structure)

# train model
opt = Optimizer(sc.get_fit_data())
opt.train()
print('RMSE train : {:.4f}'.format(opt.rmse_training))
print('RMSE test  : {:.4f}'.format(opt.rmse_test))

# construct force constant potential
fcp = ForceConstantPotential(cs, opt.parameters)
fcp.save_to_file('force_constant_potential')
