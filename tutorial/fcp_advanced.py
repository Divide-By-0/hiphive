from hiphive import HiPhive, ForceConstantPotential, ForceConstantModel
from ase.build import bulk
from ase.io import read
import numpy as np
# End import


# Start functions
def _get_orbits(self):
    atoms = bulk('Al', cubic=True).repeat(3)
    fcm = ForceConstantModel(atoms, fcp)
    fcm.parameters = self.get_parameters()
    return fcm.get_data()


HiPhive.get_orbits = _get_orbits


def _show_orbits(self, verbosity=1):
    import numpy as np
    for orbit in sorted(self.get_orbits(), key=lambda k: k['size']):
        print('  order: {}'.format(orbit['order']), end='')
        print('  size: {:.3f}'.format(orbit['size']), end='')
        print('  prototype: {:}'.format(orbit['prototype']), end='')
        print('  trace: {:}'.format(np.trace(orbit['fc'])), end='')
        print('')


HiPhive.show_orbits = _show_orbits
# End functions

# Start preparations
print('\nPreparations')
np.set_printoptions(precision=5, suppress=True)
training_structure = read('reference-data/training-configurations.xyz', 0)
prim = bulk('Al')
# End preparations

# Start training
print('\nTraining')
fcp = ForceConstantPotential(prim, [6.0])
hp = HiPhive(fcp)
hp.add_structure(training_structure)
hp.update_fit_data()
M, f = hp.get_fit_data()
print('Number of force components: {}'.format(f.shape))
print('Dimensions of sampling matrix: {}'.format(M.shape))
a = np.linalg.lstsq(M, f)[0]
hp.set_irreducible_parameters(a)
hp.show_orbits()
# End training
