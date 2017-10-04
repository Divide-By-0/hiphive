import hiphive as hp
from hiphive.fitting import fit_methods
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np
# End 0a


# Start 0b
def analyze_fcp(fitjob):
    atoms = bulk('Al', cubic=True).repeat(3)
    fcm = hp.ForceConstantModel(atoms, fcp)
    fcm.parameters = fitjob.get_parameters()
    clusters = fcm.get_data()
    for cluster in clusters:
        print('  order: {}'.format(cluster['order']), end='')
        print('  size: {:.3f}'.format(cluster['size']), end='')
        print('  prototype: {:}'.format(cluster['prototype']), end='')
        print('  parameters:', end='')
        for p in cluster['parameters']:
            print(' {:8.4f}'.format(p), end='')
        print('')
# End 0b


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
print('\nPrepare fitting the force constant potential')
fitjob = hp.FitJob(fcp, supercells)
fitjob.update_fit_data()
M, f = fitjob.get_all_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
# End 1c

# Start 1d
print('\nFit parameters using least squares')
a = np.linalg.lstsq(M, f)[0]
fitjob.set_irreducible_parameters(a)
analyze_fcp(fitjob)
# End 1d

# Start 2a
print('\nFit parameters using LASSO')
a = fit_methods.fit_lasso(M, f)[0]
fitjob.set_irreducible_parameters(a)
analyze_fcp(fitjob)
# End 2a

# Start 2b
print('\nFit parameters using Bayesian ridge regression')
a = fit_methods.fit_bayesian_ridge(M, f)
fitjob.set_irreducible_parameters(a)
analyze_fcp(fitjob)
# End 2b

# Start 2c
print('\nInterfacing directly with scikit-learn')
# End 2c
