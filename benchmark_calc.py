import time
from hiphive import ForceConstantPotential, ForceConstantModel
import numpy as np
from ase.build import bulk
from hiphive.calculators import FCMCalculator, ASECalculator


# Setup prim, atoms and fcp, fcm
prim = bulk('Al')
atoms = bulk('Al', cubic=True).repeat(3)
fcp = ForceConstantPotential(prim, [5.0, 5.0, 5.0])
fcm = ForceConstantModel(atoms, fcp)

# setup fcm calc
fcm_calc = FCMCalculator(fcm)
params = np.random.random((len(fcm_calc.parameters),))
fcm_calc.set_parameters(params)
displacements = np.random.normal(0.0, 0.1, atoms.positions.shape)

forces_fcm_calc = fcm_calc.calc_forces(displacements)
# calc forces
t0 = time.time()
forces_fcm_calc = fcm_calc.calc_forces(displacements)
t1 = time.time()
print('\n\nFC Caclulator Time : {:.4f}'.format(t1-t0))
