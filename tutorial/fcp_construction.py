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
# End 1d

# Start 1e
fitjob.set_irreducible_parameters(a)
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
# End 1e
