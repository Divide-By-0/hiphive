'''
Calculate third order properties using a ForceConstantPotential and feeding
the resulting force constants to phono3py.

Runs in approximately xxxxx seconds on an Intel Core i5-4670K CPU.

Todo
----
Somehow add usage of phono3py here and extract something interesting?
'''

from ase.build import bulk
from hiphive import ForceConstantPotential

# parameters
dim = 5

# get force constants
fcp = ForceConstantPotential.load_from_file('force_constant_potential')
prim = bulk('Ni')
atoms_dim = prim.repeat(dim)
fcs = fcp.get_force_constants(atoms_dim)

fc3 = fcs.get_fc_array(order=3)
pass
