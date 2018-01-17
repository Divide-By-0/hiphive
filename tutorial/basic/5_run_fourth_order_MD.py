'''
Run molecular dynamics simulations using the fourth order
HiPhive force constant potential and the ASE MD module.

Runs in approximately 500 seconds on an Intel Core i5-4670K CPU.
'''
import os
import numpy as np
from ase.build import bulk
from hiphive import ForceConstantPotential
from hiphive.calculators import ForceConstantCalculator

from ase import units
from ase.io.trajectory import Trajectory
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.langevin import Langevin
from ase.md import MDLogger


# parameters
cell_size = 6  # system size
number_of_MD_steps = 1000
timestep = 5  # in fs
dump_interval = 20

temperatures = [600, 1200]
log_file = 'md_runs/logs_T{}'
traj_file = 'md_runs/trajs_T{}.traj'

# set up supercell
atoms = bulk('Ni').repeat(cell_size)
reference_positions = atoms.get_positions()

# get force constant calculator
fcp = ForceConstantPotential.load_from_file('force_constant_potential')
fcs = fcp.get_force_constants(atoms)
calc = ForceConstantCalculator(atoms, fcs)
atoms.set_calculator(calc)

if not os.path.isdir(os.path.dirname(log_file)):
    os.mkdir(os.path.dirname(log_file))

# run molecular dynamics simulations
for T in temperatures:
    dyn = Langevin(atoms, timestep * units.fs, T * units.kB, 0.02)
    logger = MDLogger(dyn, atoms, log_file.format(T), header=True,
                      stress=False, peratom=True, mode='w')
    traj_writer = Trajectory(traj_file.format(T), 'w', atoms)
    dyn.attach(logger, interval=dump_interval)
    dyn.attach(traj_writer.write, interval=dump_interval)

    # run MD
    MaxwellBoltzmannDistribution(atoms, T * units.kB)
    dyn.run(number_of_MD_steps)

# compute mean-square displacement from MD trajectories
for T in temperatures:
    traj_reader = Trajectory(traj_file.format(T), 'r')
    msd = []
    for atoms in [a for a in traj_reader][10:]:
        displacements = atoms.positions - reference_positions
        msd.append(np.mean(np.sum(displacements**2, axis=1)))
    print('T = {:4d} , msd = {:.5f} A**2'.format(T, np.mean(msd)))
