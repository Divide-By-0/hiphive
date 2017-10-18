import numpy as np
from ase.io import read
import matplotlib.pyplot as plt
from lammps_tools.ase_calculators import get_single_calculator

from hiphive import HiPhive
from hiphive.calculators import ASECalculator
from hiphive.io.phonopy import read_phonopy_fc2_hdf5, read_phonopy_fc3_hdf5


atoms_phono3py = read('phono3py_calculation/SPOSCAR')
fc2_phono3py = read_phonopy_fc2_hdf5('phono3py_calculation/fc2.hdf5')
fc3_phono3py = read_phonopy_fc3_hdf5('phono3py_calculation/fc3.hdf5')

# Compare fcs
# ------------

# Model 2
hp2 = HiPhive.load_from_file('hp_model2.pickle')
fc2_hiphive = hp2.get_force_constants(atoms_phono3py, 'arrays', order=2)
fc2_error = np.linalg.norm(fc2_phono3py - fc2_hiphive) / np.linalg.norm(fc2_phono3py)
print('Model 2:')
print('    FC2 relative error {}'.format(fc2_error))
print('')

# Model 3
hp3 = HiPhive.load_from_file('hp_model3.pickle')
fc2_hiphive = hp3.get_force_constants(atoms_phono3py, 'arrays', order=2)
fc3_hiphive = hp3.get_force_constants(atoms_phono3py, 'arrays', order=3)
fc2_error = np.linalg.norm(fc2_phono3py - fc2_hiphive) / np.linalg.norm(fc2_phono3py)
fc3_error = np.linalg.norm(fc3_phono3py - fc3_hiphive) / np.linalg.norm(fc3_phono3py)
print('Model 2:')
print('    FC2 relative error {}'.format(fc2_error))
print('    FC3 relative error {}'.format(fc3_error))

# Model 4
hp4 = HiPhive.load_from_file('hp_model4.pickle')
fc2_hiphive = hp4.get_force_constants(atoms_phono3py, 'arrays', order=2)
fc3_hiphive = hp4.get_force_constants(atoms_phono3py, 'arrays', order=3)
fc2_error = np.linalg.norm(fc2_phono3py - fc2_hiphive) / np.linalg.norm(fc2_phono3py)
fc3_error = np.linalg.norm(fc3_phono3py - fc3_hiphive) / np.linalg.norm(fc3_phono3py)
print('Model 2:')
print('    FC2 relative error {}'.format(fc2_error))
print('    FC3 relative error {}'.format(fc3_error))


# Energy vs displacements
# ------------------------

disps = []
for structure in hp2._structure_list:
    disps.extend(structure.displacements.flatten())


dx_vals = np.linspace(-0.2, 0.2, 35)
potential_file = '/home/erikfr/projects/lammps_potentials/Si.tersoff'

calcs = {}
calcs['tersoff'] = get_single_calculator(potential_file, 'Si', 'tersoff', pair_coeff_tag='Si(B)')
calcs['Model 2']  = ASECalculator(atoms_phono3py, hp2.get_force_constants(atoms_phono3py))
calcs['Model 3'] = ASECalculator(atoms_phono3py, hp3.get_force_constants(atoms_phono3py))
calcs['Model 4'] = ASECalculator(atoms_phono3py, hp4.get_force_constants(atoms_phono3py))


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
ax1 = plt.gca()

ax2 = ax1.twinx()
ax2.hist(disps, normed=True, bins=25, alpha=0.3)
ax2.set_ylabel('Displacement distribution', fontsize=14)

for key in sorted(energy_data.keys()):
    style = 'o' if key == 'tersoff' else '-'
    ax1.plot(energy_data[key][:, 0], energy_data[key][:, 1], style, linewidth=2.5, markersize=9, label=key)

ax1.set_xlabel('Displacement (Å)', fontsize=14)
ax1.set_ylabel('Energy (eV/atom)', fontsize=14)
ax1.set_xlim([np.min(dx_vals), np.max(dx_vals)])
ax1.set_ylim(bottom=0.0)
ax1.legend()
plt.tight_layout()
plt.show()
