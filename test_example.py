import hiphive
from ase.build import bulk
from hiphive.calculators import FCMCalculator
import numpy as np
from hiphive.fitting.fit_job import get_hyper_vectors

# Create some super cell and a prototype primitive lattice
atoms = bulk('Si', cubic=True).repeat(3)
prim = bulk('Si')

# Create the primitive potential by specifying cutoffs and prim lattice
fcp = hiphive.ForceConstantPotential(prim, [5.3, 5.3])

# Apply the prim potential to the supercell
fcm = hiphive.ForceConstantModel(atoms, fcp)

# Create an calculator from the force constant model
calc = FCMCalculator(fcm)

# Get the constraint matrices from the primitive potential
constraint_matrices = fcp.get_sum_rule_constraint_matrices()

# Get the corresponding hyper vectors
hv = get_hyper_vectors(constraint_matrices)

# Normalize hyper vectors with 0.1
n=0
for orbit in fcp.orbits:
    for i in range(len(orbit.parameters)):
        hv[:, n] /= 0.1*orbit.order
        n += 1


hp = np.random.random(hv.shape[0])

params = np.dot(hp, hv)
calc.set_parameters(params)
F = calc.calc_forces(np.random.random((len(fcm.atom_list), 3)))
print(np.sum(F, axis=0))
data = fcm.get_data()
print(data[1])
fcs = fcm.get_forceconstants()
print(fcs[(0,20)])
