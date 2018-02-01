'''
Calculate third order properties using a ForceConstantPotential and feeding
the resulting force constants to phono3py.

Note that in order to feed force constants to phonopy we must use the correct
supercell structure (SPOSCAR).

Runs in approximately 180 seconds on an Intel Core i5-4670K CPU.
'''
import h5py
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms
from ase.io import write
from ase.build import bulk
from hiphive import ForceConstantPotential
from hiphive.io.phonopy import write_phonopy_fc2, write_phonopy_fc3
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

# parameters
dim = 5
mesh = 14
temperatures = [300, 1200]

# get phono3py supercell
prim = bulk('Ni')
atoms_phonopy = PhonopyAtoms(symbols=prim.get_chemical_symbols(),
                             scaled_positions=prim.get_scaled_positions(),
                             cell=prim.cell)
phonopy = Phonopy(atoms_phonopy, supercell_matrix=dim*np.eye(3),
                  primitive_matrix=None)

# get force constants
supercell = phonopy.get_supercell()
supercell = Atoms(cell=supercell.cell, numbers=supercell.numbers, pbc=True,
                  scaled_positions=supercell.get_scaled_positions())

fcp = ForceConstantPotential.load_from_file('fcc-nickel.fcp')
fcs = fcp.get_force_constants(supercell)

# Write force constants and POSCAR
write_phonopy_fc2('fc2.hdf5', fcs)
write_phonopy_fc3('fc3.hdf5', fcs)
write('POSCAR', prim)

# Call phono3py
phono3py_cmd = 'phono3py --dim="{0} {0} {0}" --fc2 --fc3 --br --mesh="'\
               '{1} {1} {1}" --ts="{2}"'.format(
                dim, mesh, ' '.join(str(T) for T in temperatures))
subprocess.call(phono3py_cmd, shell=True)

# Collect phono3py
with h5py.File('kappa-m{0}{0}{0}.hdf5'.format(mesh), 'r') as hf:
    temperatures = hf['temperature'][:]
    kappa = hf['kappa'][:]
    frequency = hf['frequency'][:]
    gamma = hf['gamma'][:]

# Print conductivity
for i, T in enumerate(temperatures):
    kappa_tensor = np.diag(kappa[i][0:3])
    print('Thermal conductivity T={}K\n{}'.format(T, kappa_tensor))

# plot something
ms = 4
fs = 14
plt.figure()
plt.plot(frequency.flatten(), gamma[-1].flatten(), 'o', ms=ms)

plt.xlabel('Frequency (THz)', fontsize=fs)
plt.ylabel('Gamma (THz)', fontsize=fs)
plt.xlim(left=0)
plt.ylim(bottom=0)

plt.title('T={}K'.format(temperatures[-1]))
plt.gca().tick_params(labelsize=fs)
plt.tight_layout()

plt.savefig('frequency_gamma.pdf')
plt.show()
