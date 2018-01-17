import numpy as np
import matplotlib.pyplot as plt

from ase.build import bulk
from ase.io import read

from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

from hiphive import ClusterSpace, StructureContainer, ForceConstantPotential
from hiphive.fitting import Optimizer


def get_band(q_start, q_stop, N):
    """ Return path between q_start and q_stop """
    return np.array([q_start + (q_stop-q_start)*i/(N-1) for i in range(N)])


# parameters
THz2meV = 4.13567
cutoffs = [4.2]

T1 = 100
T2 = 1000

dim = 3
prim = bulk('Ni')
atoms_dim = prim.repeat(dim)

# ------------------------------

# setup phonon dispersion
Nq = 51
G2X = get_band(np.array([0, 0, 0]), np.array([0.5, 0.5, 0]), Nq)
X2K2G = get_band(np.array([0.5, 0.5, 1.0]), np.array([0, 0, 0]), Nq)
G2L = get_band(np.array([0, 0, 0]), np.array([0.5, 0.5, 0.5]), Nq)
bands = [G2X, X2K2G, G2L]


band_structures = []
for T in [T1, T2]:

    # Read data and setup atoms objects
    atoms_md = read('md_runs/MD_config_T{:}.xyz'.format(T))

    # Setup FCP and HiPhive
    cs = ClusterSpace(prim, cutoffs)
    sc = StructureContainer(cs)
    sc.add_structure(atoms_md)
    opt = Optimizer(sc.get_fit_data())
    opt.train()

    # Get FCs
    fcp = ForceConstantPotential(cs, opt.parameters)
    fcs = fcp.get_force_constants(atoms_dim)

    # Run phonopy
    atoms_phonopy = PhonopyAtoms(symbols=prim.get_chemical_symbols(),
                                 scaled_positions=prim.get_scaled_positions(),
                                 cell=prim.cell)
    phonopy = Phonopy(atoms_phonopy, supercell_matrix=dim*np.eye(3),
                      primitive_matrix=None)
    phonopy.set_force_constants(fcs.get_fc_array(order=2))

    # get phonon bands
    phonopy.set_band_structure(bands)
    qvecs, qnorms, freqs, _ = phonopy.get_band_structure()
    band_structures.append([T, qnorms, freqs])


# -----------------------------------------

fig = plt.figure()
lw = 2.0
fs = 14.0
blue = '#1f77b4'
orange = '#ff7f0e'

kpts = [0.0, qnorms[0][-1], qnorms[1][-1], qnorms[2][-1]]
kpts_labels = ['$\\Gamma$', 'X', '$\\Gamma$', 'L']

plt.axvline(x=kpts[1], color='k', linewidth=0.9)
plt.axvline(x=kpts[2], color='k', linewidth=0.9)

for color, (T, qnorms, freqs) in zip([blue, orange], band_structures):

    for q, freq, in zip(qnorms, freqs):
        plt.plot(q, freq * THz2meV, color=color, linewidth=lw)
    plt.plot(np.nan, np.nan, color=color, linewidth=lw, label='T = %d' % T)

plt.xlabel('Wave vector $\\vec{q}$', fontsize=fs)
plt.ylabel('$\omega$ (meV)', fontsize=fs)
plt.xticks(kpts, kpts_labels, fontsize=fs)
plt.xlim([0.0, qnorms[-1][-1]])
plt.ylim([0.0, 50.0])

plt.legend()
plt.tight_layout()
plt.show()
