import numpy as np
from ase import Atoms
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.units import THzToEv


def get_bcc_path(N=100):
    def get_path(q_start, q_stop, N):
        """ Return path between q_start and q_stop """
        return np.array([q_start + (q_stop-q_start) * i / (N - 1) for i in range(N)])

    N2G = get_path(np.array([0, 0, 0.5]), np.array([0, 0, 0]), N)
    G2H = get_path(np.array([0, 0, 0]), np.array([0.5, -0.5, 0.5]), N)
    H2P2G = get_path(np.array([0.5, 0.5, 0.5]), np.array([0, 0, 0]), N)
    bands = [N2G, G2H, H2P2G]
    return bands


def get_dispersion(fcp, size):
    # set up phonopy and get FCs
    prim = fcp.primitive_structure
    atoms_phonopy = PhonopyAtoms(symbols=prim.get_chemical_symbols(),
                                 scaled_positions=prim.get_scaled_positions(),
                                 cell=prim.cell)
    phonon = Phonopy(atoms_phonopy, supercell_matrix=size*np.eye(3),
                     primitive_matrix=None)
    supercell = Atoms(
        cell=phonon.supercell.cell,
        numbers=phonon.supercell.numbers,
        pbc=True,
        scaled_positions=phonon.supercell.get_scaled_positions())

    fcs = fcp.get_force_constants(supercell)
    phonon.force_constants = fcs.get_fc_array(order=2)

    # get phonon dispersion
    path = get_bcc_path()
    phonon.run_band_structure(path)
    qnorms = phonon.band_structure.distances
    freqs = phonon.band_structure.frequencies
    freqs = [THzToEv * 1e3 * f for f in freqs]
    return qnorms, freqs
