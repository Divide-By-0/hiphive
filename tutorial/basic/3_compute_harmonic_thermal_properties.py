'''
Calculate thermal properties within the harmonic approximation using a
HiPhive force constant potential in combination with phonopy.

Runs in approximately 30 seconds on an Intel Core i5-4670K CPU.
'''
import numpy as np
import matplotlib.pyplot as plt

from ase.build import bulk
from hiphive import ForceConstantPotential

from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms


def get_band(q_start, q_stop, N):
    """ Return path between q_start and q_stop """
    return np.array([q_start + (q_stop-q_start)*i/(N-1) for i in range(N)])


# parameters
THz2meV = 4.13567
dim = 5  # dimension in phonopy calculation
Nq = 51  # Number of q-points along each path
mesh = [32, 32, 32]  # q-point mesh for MSD calculation
temperatures = [600, 1200]  # temperatures for evaluating MSD

# get force constants
fcp = ForceConstantPotential.load_from_file('force_constant_potential')
prim = bulk('Ni')
atoms_dim = prim.repeat(dim)
fcs = fcp.get_force_constants(atoms_dim)

# FCC q-point paths
G2X = get_band(np.array([0, 0, 0]), np.array([0.5, 0.5, 0]), Nq)
X2K2G = get_band(np.array([0.5, 0.5, 1.0]), np.array([0, 0, 0]), Nq)
G2L = get_band(np.array([0, 0, 0]), np.array([0.5, 0.5, 0.5]), Nq)
bands = [G2X, X2K2G, G2L]

# run phonopy
atoms_phonopy = PhonopyAtoms(symbols=prim.get_chemical_symbols(),
                             scaled_positions=prim.get_scaled_positions(),
                             cell=prim.cell)
phonopy = Phonopy(atoms_phonopy, supercell_matrix=dim*np.eye(3),
                  primitive_matrix=None)
phonopy.set_force_constants(fcs.get_fc_array(order=2))

# get phonon dispersion
phonopy.set_band_structure(bands)
qvecs, qnorms, freqs, _ = phonopy.get_band_structure()

# get mean square displacements
phonopy.set_mesh(mesh, is_eigenvectors=True, is_mesh_symmetry=False)
phonopy.set_thermal_displacements(temperatures=temperatures)
_, msd = phonopy.get_thermal_displacements()
msd = np.sum(msd, axis=1)  # sum msd_x, msd_y, msd_z
for T, m in zip(temperatures, msd):
    print('T = {:4d} , msd = {:.5f} A**2'.format(T, m))

# plot dispersion
fig = plt.figure()
lw = 2.0
fs = 14.0
blue = '#1f77b4'

kpts = [0.0, qnorms[0][-1], qnorms[1][-1], qnorms[2][-1]]
kpts_labels = ['$\\Gamma$', 'X', '$\\Gamma$', 'L']

plt.axvline(x=kpts[1], color='k', linewidth=0.9)
plt.axvline(x=kpts[2], color='k', linewidth=0.9)

for q, freq, in zip(qnorms, freqs):
    plt.plot(q, freq * THz2meV, color=blue, linewidth=lw)

plt.xlabel('Wave vector $\\vec{q}$', fontsize=fs)
plt.ylabel('$\omega$ (meV)', fontsize=fs)
plt.xticks(kpts, kpts_labels, fontsize=fs)
plt.xlim([0.0, qnorms[-1][-1]])
plt.ylim([0.0, 50.0])

plt.tight_layout()
plt.savefig('phonon_dispersion.png')
plt.show()
