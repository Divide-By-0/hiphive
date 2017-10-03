from ase.build import bulk
import numpy as np
from lammps_tools.ase_calculators import get_single_calculator
from hiphive import ForceConstantPotential, FitJob, ForceConstantModel

prim = bulk('Ta', 'bcc', a=3.3)

potential_file = '/home/erikfr/projects/lammps_potentials/Ta1_Ravelo_2013.eam.alloy'
calc = get_single_calculator(potential_file, 'Ta', 'eam/alloy')


# Generate dummy supercells
supercells = []
for _ in range(10):
    atoms = bulk('Ta', 'bcc', a=3.3, cubic=True).repeat(5)
    ideal_positions = atoms.get_positions()

    seed = np.random.randint(1, 1e8)
    atoms.rattle(0.05, seed=seed)
    atoms.set_calculator(calc)
    forces = atoms.get_forces()
    displacements = atoms.positions - ideal_positions

    atoms.new_array('forces', forces)
    atoms.new_array('displacements', displacements)
    atoms.positions = ideal_positions
    supercells.append(atoms)


# setup FCP
fcp = ForceConstantPotential(prim, [5.3, 3.5])

# setup fitjob
fitjob = FitJob(fcp, supercells)
fitjob.add_atoms(supercells[-1])

# get fit data
fitjob.compute_fit_data()
M, f = fitjob.get_all_fit_data()

# fit and get fcs
a = np.linalg.lstsq(M, f)[0]
fitjob.set_irreducible_parameters(a)
parameters = fitjob.get_parameters()

phonopy_atoms = bulk('Ta', 'bcc', a=3.3, cubic=True).repeat(5)
fcm = ForceConstantModel(phonopy_atoms, fcp)
fcm.parameters = parameters
fcs = fcm.get_all_fcs()
