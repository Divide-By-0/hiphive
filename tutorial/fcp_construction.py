import hiphive as hp
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np
# End 0

# Start 1a
print('Set up force constant potential')
prim = bulk('Al')
fcp = hp.ForceConstantPotential(prim, [5.2, 3.0])
# End 1a

# Start 1b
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
# End 1b

# Start 1c
print('\nInitialize fit job')
fitjob = hp.FitJob(fcp, supercells)
# End 1c

# Start 1d
print('\nFit force constant potential')
fitjob.update_fit_data()
M, f = fitjob.get_all_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
a = np.linalg.lstsq(M, f)[0]
fitjob.set_irreducible_parameters(a)
# End 1d

# Start 1e
print('\nAnalyze the force constants')
clusters = fcp.get_irreducible_clusters()
for cluster in clusters:
    print('order: {}'.format(cluster['order']), end='')
    print('size: {}'.format(cluster['size']), end='')
    print('trace: {}'.format(np.trace(cluster['parameters'])), end='')
    print('')
# End 1e

# Start 2a
print('\nOptimize using LASSO')
# End 2a

# Start 2b
print('\nOptimize using Kernel ridge regression')
# End 2b

# Start 2c
print('\nInterfacing directly with scikit-learn')
# End 2c
