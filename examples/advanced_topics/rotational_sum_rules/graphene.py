import numpy as np
from matplotlib import pyplot as plt
from ase.io import read
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from ase.lattice.hexagonal import Graphene

from hiphive import ForceConstants, ClusterSpace, ForceConstantPotential, StructureContainer
from hiphive.fitting import Optimizer
from hiphive import enforce_rotational_sum_rules
from hiphive.utilities import extract_parameters

# parameters
cutoff = 8
dim = 7
mesh = [24] * 3
a0 = 2.466340583      # Lattice parameter DFT - gamma 5x5x1 kpoints
vacuum = 40


def THz_to_meV(THz):
    return THz * 4.13567


# set up prim structure
prim = Graphene(symbol='C', latticeconstant={'a': a0, 'c': vacuum})

# Init phonopy
phonopy_prim = PhonopyAtoms(numbers=prim.numbers, positions=prim.positions, cell=prim.cell)
phonopy = Phonopy(phonopy_prim, supercell_matrix=np.diag([dim, dim, 1]), primitive_matrix=None)
phonopy.generate_displacements()

# load the precalculated single phonopy supercell with displacements and forces
supercell = read('graphene_supercell.extxyz')

# Add forces to phonopy and calcualte force constants
phonopy.set_forces([supercell.arrays['forces']])
phonopy.produce_force_constants()
fcs_phonopy = ForceConstants.from_arrays(supercell, phonopy.get_force_constants())

# Define band path
N_band_pts = 100
G2K = np.linspace([0.0, 0.0, 0.0], [1/3, 1/3, 0.0], N_band_pts)
K2M = np.linspace([1/3, 1/3, 0.0], [1/2, 0.0, 0.0], N_band_pts)
M2G = np.linspace([1/2, 0.0, 0.0], [0.0, 0.0, 0.0], N_band_pts)
bands = [G2K, K2M, M2G]


def plot_dispersion(fcs, color, label):
    # set force constants
    phonopy.set_force_constants(fcs.get_fc_array(order=2))

    # get dispersion
    phonopy.set_band_structure(bands)
    _, qnorms, freqs, _ = phonopy.get_band_structure()
    energies = THz_to_meV(np.array(freqs))
    qnorms = np.array(qnorms)

    lines = plt.plot(qnorms.ravel(), energies.reshape(-1, 6), color=color)
    lines[0].set_label(label)


# plot phonopy dispersion
plot_dispersion(fcs_phonopy, 'tab:blue', 'phonopy')

# get hiphive dispersion
cs = ClusterSpace(prim, [cutoff])
parameters = extract_parameters(fcs_phonopy, cs)
fcp = ForceConstantPotential(cs, parameters)
fcs_hiphive = fcp.get_force_constants(supercell)
plot_dispersion(fcs_hiphive, 'tab:orange', 'hiphive')

# plot rotational dispersion
enforced_parameters = enforce_rotational_sum_rules(cs, parameters, ['Huang', 'Born-Huang'])
fcp_enforced = ForceConstantPotential(cs, enforced_parameters)
fcs_hiphive_enforced = fcp_enforced.get_force_constants(supercell)
plot_dispersion(fcs_hiphive_enforced, 'tab:green', 'hiphive rotational')

# BONUS!
sc = StructureContainer(cs)
sc.add_structure(supercell)
opt = Optimizer(sc.get_fit_data())
opt.train()
parameters_fitted = opt.parameters
fcp_fitted = ForceConstantPotential(cs, parameters_fitted)
fcs_fitted = fcp_fitted.get_force_constants(supercell)
plot_dispersion(fcs_fitted, 'tab:red', 'hiphive fitted')

# fit enforce
enforced_parameters = enforce_rotational_sum_rules(cs, parameters_fitted, ['Huang', 'Born-Huang'])
fcp_enforced = ForceConstantPotential(cs, enforced_parameters)
fcs_hiphive_enforced = fcp_enforced.get_force_constants(supercell)
plot_dispersion(fcs_hiphive_enforced, 'tab:purple', 'hiphive fitted rotational')

# show
plt.legend()
plt.xlim(0, 0.15)
plt.ylim(-5, 25)

plt.xlabel('Wave vector')
plt.ylabel('Energy (meV)')

plt.savefig('graphene_phonon_dispersion.svg')
plt.show()
