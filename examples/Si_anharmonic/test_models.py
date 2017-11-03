import numpy as np
from ase.io import read
import matplotlib.pyplot as plt
#from lammps_tools.ase_calculators import get_single_calculator

from hiphive import StructureContainer
from hiphive.fitting import Optimizer
from hiphive import ForceConstantPotential
from hiphive.calculators import ASECalculator
from hiphive.io.phonopy import read_phonopy_fc2_hdf5, read_phonopy_fc3_hdf5

atoms_phono3py = read('phono3py_calculation/SPOSCAR')
fc2_phono3py = read_phonopy_fc2_hdf5('phono3py_calculation/fc2.hdf5')
fc3_phono3py = read_phonopy_fc3_hdf5('phono3py_calculation/fc3.hdf5')

# Compare fcs
# ------------

# Model 2
sc2 = StructureContainer.load_from_file('sc_model2.pickle')
opt = Optimizer(sc2.get_fit_data())
opt.train()

fcp = ForceConstantPotential(sc2._cs, opt.parameters)
fcs_model2 = fcp.get_force_constants(atoms_phono3py)

fc2_error = np.linalg.norm(fc2_phono3py - fcs_model2.get_fc_array(order=2)) \
            / np.linalg.norm(fc2_phono3py)
print('Model 2:')
print('    FC2 relative error {}'.format(fc2_error))
print('')


# Model 3
sc3 = StructureContainer.load_from_file('sc_model3.pickle')
opt = Optimizer(sc3.get_fit_data())
opt.train()

fcp = ForceConstantPotential(sc3._cs, opt.parameters)
fcs_model3 = fcp.get_force_constants(atoms_phono3py)

fc2_error = np.linalg.norm(fc2_phono3py - fcs_model3.get_fc_array(order=2)) \
            / np.linalg.norm(fc2_phono3py)
fc3_error = np.linalg.norm(fc3_phono3py - fcs_model3.get_fc_array(order=3)) \
            / np.linalg.norm(fc3_phono3py)
print('Model 3:')
print('    FC2 relative error {}'.format(fc2_error))
print('    FC3 relative error {}'.format(fc3_error))


# Model 4
sc4 = StructureContainer.load_from_file('sc_model4.pickle')
opt = Optimizer(sc4.get_fit_data())
opt.train()
fcp = ForceConstantPotential(sc4._cs, opt.parameters)
fcs_model4 = fcp.get_force_constants(atoms_phono3py)
fc2_error = np.linalg.norm(fc2_phono3py - fcs_model4.get_fc_array(order=2)) \
            / np.linalg.norm(fc2_phono3py)
fc3_error = np.linalg.norm(fc3_phono3py - fcs_model4.get_fc_array(order=3)) \
            / np.linalg.norm(fc3_phono3py)
print('Model 4:')
print('    FC2 relative error {}'.format(fc2_error))
print('    FC3 relative error {}'.format(fc3_error))

asd

# Energy vs displacements
# ------------------------

dx_vals = np.linspace(-0.2, 0.2, 35)

potential_file = '/home/erikfr/projects/lammps_potentials/Si.tersoff'

calcs = {}
calcs['tersoff'] = get_single_calculator(potential_file, 'Si', 'tersoff',
                                         pair_coeff_tag='Si(B)')
calcs['Model 2'] = ASECalculator(atoms_phono3py, fcs_model2.get_fc_dict())
calcs['Model 3'] = ASECalculator(atoms_phono3py, fcs_model3.get_fc_dict())
calcs['Model 4'] = ASECalculator(atoms_phono3py, fcs_model4.get_fc_dict())


energy_data = {}
for key, calc in calcs.items():
    atoms = atoms_phono3py.copy()
    atoms.set_calculator(calc)
    E0 = atoms.get_potential_energy()/len(atoms)
    data = []
    for dx in dx_vals:
        atoms = atoms_phono3py.copy()
        atoms.positions[0] += [dx, dx, dx]
        atoms.set_calculator(calc)
        data.append([dx, atoms.get_potential_energy()/len(atoms) - E0])
    energy_data[key] = np.array(data)

# plot results
plt.figure()

for key in sorted(energy_data.keys()):
    style = 'o' if key == 'tersoff' else '-'
    plt.plot(energy_data[key][:, 0], energy_data[key][:, 1], style,
             linewidth=2.5, markersize=8, label=key)

plt.xlabel('Displacement (Å)', fontsize=14)
plt.ylabel('Energy (eV/atom)', fontsize=14)
plt.xlim([np.min(dx_vals), np.max(dx_vals)])
plt.ylim(bottom=0.0)
plt.legend()
plt.tight_layout()
plt.show()
