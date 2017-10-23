'''
Tests that all calculators using the same parameters return the same forces
'''

from hiphive import ForceConstantPotential, ForceConstantModel
import numpy as np
from ase.build import bulk
from hiphive.calculators import FCMCalculator, ASECalculator


# Setup prim, atoms and fcp, fcm
prim = bulk('Si')
atoms = bulk('Si', cubic=True).repeat(2)
fcp = ForceConstantPotential(prim, [4.0, 4.0])
fcm = ForceConstantModel(atoms, fcp)

# setup fcm calc
fcm_calc = FCMCalculator(fcm)
params = np.random.random((len(fcm_calc.parameters),))
fcm_calc.set_parameters(params)

# setup ase calc
fcm.parameters = params
fcs = fcm.get_forceconstants()
ase_calc = ASECalculator(atoms, fcs.get_fc_dict())

# generate displacements
displacements = np.random.normal(0.0, 0.1, atoms.positions.shape)
atoms_tmp = atoms.copy()
atoms_tmp.positions += displacements
atoms_tmp.set_calculator(ase_calc)

# calc forces
forces_fcm_calc = fcm_calc.calc_forces(displacements)
forces_ase_calc = atoms_tmp.get_forces()

diff = np.linalg.norm(forces_fcm_calc - forces_ase_calc)
assert diff < 1e-10, 'Forces from FCM/ASE calc did not match: {}'.format(diff)
