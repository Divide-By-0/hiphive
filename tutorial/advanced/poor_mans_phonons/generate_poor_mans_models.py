import numpy as np
import matplotlib.pyplot as plt

from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from hiphive import ClusterSpace, ForceConstantPotential
from hiphive.self_consistent_phonons import poor_mans_scp
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms


THz2meV = 4.13567


def get_band(q_start, q_stop, N):
    """ Return path between q_start and q_stop """
    return np.array([q_start + (q_stop-q_start)*i/(N-1) for i in range(N)])


def get_dispersion(prim, fcp):
    # setup phonopy and get FCs
    atoms_phonopy = PhonopyAtoms(symbols=prim.get_chemical_symbols(),
                                 scaled_positions=prim.get_scaled_positions(),
                                 cell=prim.cell)
    phonopy = Phonopy(atoms_phonopy, supercell_matrix=size*np.eye(3),
                      primitive_matrix=None)
    supercell = phonopy.get_supercell()
    supercell = Atoms(cell=supercell.cell, numbers=supercell.numbers, pbc=True,
                      scaled_positions=supercell.get_scaled_positions())

    fcs = fcp.get_force_constants(supercell)
    phonopy.set_force_constants(fcs.get_fc_array(order=2))

    # get phonon dispersion
    phonopy.set_band_structure(bands)
    qvecs, qnorms, freqs, _ = phonopy.get_band_structure()
    freqs = [f * THz2meV for f in freqs]
    return qnorms, freqs


# parameters
cutoffs = [6.0]
temperatures = [200, 500, 800, 1100, 1400]
size = 6

# scp parameters
n_structures = 25
n_iterations = 30
alpha = 0.2

# phonopy parameters
Nq = 51
G2X = get_band(np.array([0, 0, 0]), np.array([0.5, 0.5, 0]), Nq)
X2K2G = get_band(np.array([0.5, 0.5, 1.0]), np.array([0, 0, 0]), Nq)
G2L = get_band(np.array([0, 0, 0]), np.array([0.5, 0.5, 0.5]), Nq)
bands = [G2X, X2K2G, G2L]

# atoms and calculator
prim = bulk('Ni')
atoms = prim.repeat(size)
calc = EMT()

# run scp
cs = ClusterSpace(atoms, cutoffs)
dispersions = dict()
parameters = dict()
for T in temperatures:
    parameters_traj = poor_mans_scp(atoms, calc, cs, T, alpha, n_iterations, n_structures)
    fcp = ForceConstantPotential(cs, parameters_traj[-1])
    dispersions[T] = get_dispersion(prim, fcp)
    parameters[T] = parameters_traj

# plot
fig = plt.figure()
lw = 2.0
fs = 14.0

cmap = plt.get_cmap('viridis')
colors = {T: cmap(i/(len(dispersions)-1)) for i, T in enumerate(temperatures)}

for T, (qnorms, freqs) in dispersions.items():
    for q, freq, in zip(qnorms, freqs):
        plt.plot(q, freq, color=colors[T], lw=lw)
    plt.plot(np.nan, np.nan, color=colors[T], lw=lw, label='T = {}'.format(T))

qpts = [0.0, qnorms[0][-1], qnorms[1][-1], qnorms[2][-1]]
qpts_labels = ['$\\Gamma$', 'X', '$\\Gamma$', 'L']
plt.axvline(x=qpts[1], color='k', linewidth=0.9)
plt.axvline(x=qpts[2], color='k', linewidth=0.9)

plt.xlabel('Wave vector $\\vec{q}$', fontsize=fs)
plt.ylabel('$\omega$ (meV)', fontsize=fs)
plt.xticks(qpts, qpts_labels, fontsize=fs)
plt.xlim([0.0, qnorms[-1][-1]])
plt.ylim([0.0, 50.0])

plt.legend(fontsize=fs-2)
plt.tight_layout()
plt.savefig('poor_mans_phonons.pdf')
