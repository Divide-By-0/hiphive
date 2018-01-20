
import numpy as np
import matplotlib.pyplot as plt
from ase.build import bulk
from ase.io.trajectory import Trajectory

cell_size = 6  # system size
temperatures = [300, 600, 900, 1200, 1500]  # , 900, 1200, 1500]
traj_file = 'md_runs/trajs_EMT_T{}.traj'
msd_harmonic = np.loadtxt('msd_harmonic')


atoms = bulk('Ni').repeat(cell_size)
reference_positions = atoms.get_positions()


# compute mean-square displacement from MD trajectories
md_msd = []
for temperature in temperatures:
    traj_reader = Trajectory(traj_file.format(temperature), 'r')
    msd = []
    for atoms in [a for a in traj_reader][10:]:
        displacements = atoms.positions - reference_positions
        msd.append(np.mean(np.sum(displacements**2, axis=1)))
    md_msd.append((temperature, np.mean(msd)))
md_msd = np.array(md_msd)

# plotting
plt.figure()
lw = 2.0
ms = 8.0
fs = 14

plt.plot(msd_harmonic[:, 0], msd_harmonic[:, 1], '-', linewidth=lw, label='Harmonic')
plt.plot(md_msd[:, 0], md_msd[:, 1], 'o', markersize=ms, label='MD EMT')

plt.xlabel('Temperature (K)', fontsize=fs)
plt.ylabel('MSD (A**2)')
plt.xlim([0, 1600])


plt.legend()
plt.tight_layout()
plt.show()
