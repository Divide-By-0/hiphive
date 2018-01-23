'''
Calculate third order properties using a ForceConstantPotential and feeding
the resulting force constants to phono3py.

Runs in approximately 180 seconds on an Intel Core i5-4670K CPU.
'''
import h5py
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from ase.io import write
from ase.build import bulk
from hiphive import ForceConstantPotential
from hiphive.io.phonopy import write_phonopy_fc2, write_phonopy_fc3

# parameters
dim = 5
mesh = 14
T = 900

# get force constants
fcp = ForceConstantPotential.load_from_file('fcc-nickel.fcp')
prim = bulk('Ni')
atoms_dim = prim.repeat(dim)
fcs = fcp.get_force_constants(atoms_dim)

# Write force constants and POSCAR
write_phonopy_fc2('fc2.hdf5', fcs)
write_phonopy_fc3('fc3.hdf5', fcs)
write('POSCAR', prim)

# Call phono3py
phono3py_cmd = 'phono3py --dim="5 5 5" --fc2 --fc3 --br --mesh="{0} {0} {0}"' \
               ' --ts {1}'.format(mesh, T)
subprocess.call(phono3py_cmd, shell=True)

# Collect phono3py
with h5py.File('kappa-m{0}{0}{0}.hdf5'.format(mesh), 'r') as hf:
    temperature = hf['temperature'][:]
    kappa = hf['kappa'][:]
    frequency = hf['frequency'][:]
    gamma = hf['gamma'][:]

# Print conductivity
kappa_tensor = np.diag(kappa[0][0:3])
print('Thermal conductivity T={}K\n{}'.format(T, kappa_tensor))

# plot something
ms = 4
fs = 14
plt.figure()
plt.plot(frequency.flatten(), gamma.flatten(), 'o', ms=ms)

plt.xlabel('Frequency (THz)', fontsize=fs)
plt.ylabel('Gamma (THz)', fontsize=fs)
plt.xlim(left=0)
plt.ylim(bottom=0)

plt.gca().tick_params(labelsize=fs)
plt.tight_layout()

plt.savefig('frequency_gamma.svg')
plt.show()
