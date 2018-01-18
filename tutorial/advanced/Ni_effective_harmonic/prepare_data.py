import os
from ase.io import write
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io.trajectory import Trajectory

from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.langevin import Langevin
from ase.md import MDLogger

if not os.path.exists('md_runs'):
    os.makedirs('md_runs')


# parameters
T1 = 100
T2 = 1000
Neq = 1000
dt = 5
dump_interval = 20

# setup system
atoms_ideal = bulk('Ni').repeat(4)
calc = EMT()

for T in [T1, T2]:
    # setup MD via ASE
    atoms = atoms_ideal.copy()
    atoms.set_calculator(calc)
    dyn = Langevin(atoms, dt * units.fs, T * units.kB, 0.02)

    log_file = 'md_runs/logs_T{:}'.format(T)
    traj_file = 'md_runs/trajs_T{:}.traj'.format(T)

    logger = MDLogger(dyn, atoms, log_file, header=True, stress=False,
                      peratom=True, mode='w')
    traj_writer = Trajectory(traj_file, 'w', atoms)
    dyn.attach(logger, interval=dump_interval)
    dyn.attach(traj_writer.write, interval=dump_interval)

    # Run MD
    MaxwellBoltzmannDistribution(atoms, T * units.kB)
    dyn.run(Neq)

    # Select snapshots and write
    forces = atoms.get_forces()
    displacements = atoms.positions - atoms_ideal.get_positions()
    atoms.positions = atoms_ideal.get_positions()
    atoms.new_array('displacements', displacements)
    atoms.new_array('forces', forces)
    atoms.calc = None
    write('md_runs/MD_config_T{:}.xyz'.format(T), atoms, format='extxyz')
