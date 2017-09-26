import hofcat
from ase.build import bulk
from hofcat.calculators import FCMCalculator
import numpy as np

atoms = bulk('Si', cubic=True).repeat(3)
prim = bulk('Si')
fcp = hofcat.ForceConstantPotential(prim, [5, 5])
fcm = hofcat.ForceConstantModel(atoms, fcp)
calc = FCMCalculator(fcm)
calc.set_parameters(np.random.random(len(calc.parameters)))
F = calc.calc_forces(np.random.random((len(fcm.atom_list), 3)))
