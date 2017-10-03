import hiphive as hp
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np

print('Set up force constant potential')
prim = bulk('Al')
fcp = hp.ForceConstantPotential(prim, [5.2, 3.0])

print('\nPrepare reference data')
calc = EMT()
supercells = []
for k in range(1):
    atoms = bulk('Al', cubic=True).repeat(2)
    ideal_positions = atoms.get_positions()
    seed = np.random.randint(1, 1e8)
    atoms.rattle(0.05, seed=seed)
    displacements = atoms.positions - ideal_positions

    atoms.set_calculator(calc)
    forces = atoms.get_forces()
    print('Structure #{}:'.format(k), end='')
    print('  sdv= {:7.4f} eV/A'.format(np.std(forces)), end='')
    print('  max= {:7.4f} eV/A'.format(np.max(forces)))

    atoms.new_array('forces', forces)
    atoms.new_array('displacements', displacements)
    atoms.positions = ideal_positions
    supercells.append(atoms)

print('\nInitialize fit job')
fitjob = hp.FitJob(fcp, supercells)

print('\nFit force constant potential')
fitjob.update_fit_data()
M, f = fitjob.get_all_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
a = np.linalg.lstsq(M, f)[0]
fitjob.set_irreducible_parameters(a)

print(len(a), sorted(a))
print(len(fitjob.get_parameters()),
      sorted(fitjob.get_parameters()))

print('\nAnalyze the force constants')
atoms = bulk('Al', cubic=True).repeat(2)
seed = np.random.randint(1, 1e8)
atoms.rattle(0.05, seed=seed)
fcm = hp.ForceConstantModel(atoms, fcp)
print(fcm.get_data())

#phonopy_atoms = bulk('Ta', 'bcc', a=3.3, cubic=True).repeat(5)
#fcm.parameters = parameters
#fcs = fcm.get_all_fcs()
