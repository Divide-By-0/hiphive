import hiphive as hp
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np
# End import

# Start setup_fcp
print('Set up force constant potential')
prim = bulk('Al')
fcp = hp.ForceConstantPotential(prim, [5.2, 3.0])
# End setup_fcp

# Start prepare_reference_data
print('\nPrepare reference data')
calc = EMT()
supercells = []
for k in range(2):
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
    supercells.append(atoms.copy())
# End prepare_reference_data

# Start prepare_fitting
print('\nPrepare fitting the force constant potential')
fitjob = hp.HiPhive(fcp, supercells)
fitjob.update_fit_data()
M, f = fitjob.get_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
# End prepare_fitting

# Start fit_fcp
print('\nFit parameters using least squares')
a = np.linalg.lstsq(M, f)[0]
# End fit_fcp

# Start analyze_parameters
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
# End analyze_parameters
