import hiphive as hp
from hiphive.fitting import fit_methods
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np
# End imports


# Start functions
def _get_orbits(self):
    atoms = bulk('Al', cubic=True).repeat(3)
    fcm = hp.ForceConstantModel(atoms, fcp)
    fcm.parameters = self.get_parameters()
    return fcm.get_data()
hp.FitJob.get_orbits = _get_orbits


def _summarize_orbits(self):
    for orbit in self.get_orbits():
        print('  order: {}'.format(orbit['order']), end='')
        print('  size: {:.3f}'.format(orbit['size']), end='')
        print('  prototype: {:}'.format(orbit['prototype']), end='')
        print('  parameters:', end='')
        for p in orbit['parameters']:
            print(' {:9.5f}'.format(p), end='')
        print('')
hp.FitJob.summarize_orbits = _summarize_orbits
# End functions


# Start prepare_data
def prepare_data(seed=123, size=3):
    calc = EMT()

    atoms = bulk('Al', cubic=True).repeat(size)
    ideal_positions = atoms.get_positions()
    atoms.rattle(0.05, seed=seed)
    displacements = atoms.positions - ideal_positions

    atoms.set_calculator(calc)
    forces = atoms.get_forces()

    atoms.new_array('forces', forces)
    atoms.new_array('displacements', displacements)
    atoms.positions = ideal_positions
    return atoms
# End prepare_data

# Start setup
print('\nSet up force constant potential for fitting')
prim = bulk('Al')
fcp = hp.ForceConstantPotential(prim, [7.5, 5.5])
fitjob = hp.FitJob(fcp)
try:
    print('Reading M matrix and f vector from file...')
    M = np.load('M.npy')
    f = np.load('f.npy')
except:
    print('Creating M matrix and f vector from scratch...')
    for _ in range(10):
        conf = prepare_data(seed=np.random.randint(1, 1e8))
        fitjob.add_structure(conf)
    fitjob.update_fit_data()
    M, f = fitjob.get_all_fit_data()
    np.save('M.npy', M)
    np.save('f.npy', f)
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
# End setup

# Start least_squares
print('\nFit parameters using least squares')
a = np.linalg.lstsq(M, f)[0]
fitjob.set_irreducible_parameters(a)
fitjob.summarize_orbits()
parameters = {'least-square': a.copy()}
# End least_squares

# Start lasso
print('\nFit parameters using LASSO')
M_red = M[:200]
f_red = f[:200]
a = fit_methods.fit_lasso(M_red, f_red)[0]
fitjob.set_irreducible_parameters(a)
fitjob.summarize_orbits()
parameters['lasso'] = a.copy()
# End lasso

# Start brr
print('\nFit parameters using Bayesian ridge regression')
a = fit_methods.fit_bayesian_ridge(M_red, f_red)
fitjob.set_irreducible_parameters(a)
fitjob.summarize_orbits()
parameters['brr'] = a.copy()
# End brr
