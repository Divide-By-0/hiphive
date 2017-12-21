import numpy as np
from scipy.special import erf
from ase.neighborlist import NeighborList


def get_rattled_structures(atoms, n_configs, rattle_std):
    ''' Return list of rattled configs '''
    N = len(atoms)
    atoms_list = []
    for _ in range(n_configs):
        atoms_tmp = atoms.copy()
        displacements = np.random.normal(0.0, rattle_std, (N, 3))
        atoms_tmp.positions += displacements
        atoms_list.append(atoms_tmp)
    return atoms_list


def get_mc_rattled_structures(atoms, n_configs, rattle_std, d_min, **kwargs):

    atoms_list = []
    for _ in range(n_configs):
        atoms_tmp = atoms.copy()
        displacements = mc_rattle(atoms_tmp, rattle_std, d_min, **kwargs)
        atoms_tmp.positions += displacements
        atoms_list.append(atoms_tmp)
    return atoms_list


def _probability_mc_rattle(d, d_min, width):
    return (erf((d-d_min)/width) + 1.0) / 2


def mc_rattle(atoms, rattle_std, d_min, N_iter=10, max_attempts=5000, width=0.1, max_disp=2.0):

    atoms_rattle = atoms.copy()
    reference_positions = atoms_rattle.get_positions()
    nbr_list = NeighborList([d_min]*len(atoms_rattle), skin=0.0,
                            self_interaction=False, bothways=True)
    nbr_list.build(atoms_rattle)

    # run
    for _ in range(N_iter):
        for i in range(len(atoms_rattle)):
            i_nbrs = nbr_list.get_neighbors(i)[0]
            for n in range(max_attempts):
                delta_disp = np.random.normal(0.0, rattle_std, 3)
                atoms_rattle.positions[i] += delta_disp
                disp_i = atoms_rattle.positions[i] - reference_positions[i]
                if np.linalg.norm(disp_i) > max_disp:
                    continue
                min_distance = np.min(atoms_rattle.get_distances(i, i_nbrs, mic=True))
                if _probability_mc_rattle(min_distance, d_min, width) > np.random.random():  # accept disp
                    break
                else:  # revert disp
                    atoms_rattle[i].position -= delta_disp
            else:
                raise Exception('Reached maxmium attempts for atom {}'.format(i))
    displacements = atoms_rattle.positions - reference_positions
    return displacements
