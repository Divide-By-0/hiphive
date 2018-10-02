import numpy as np

from hiphive.force_constant_model import ForceConstantModel
from hiphive import StructureContainer
from hiphive.fitting import Optimizer

#from ase.md.velocitydistribution import PhononHarmonics
import ase.units as u

def PhononHarmonics(atoms, temp, force_constants, rng=np.random,
                    failfast=True):
    r"""Excite phonon modes to specified temperature.

    This excites all phonon modes randomly so that each contributes,
    on average, equally to the given temperature.  Both potential
    energy and kinetic energy will be consistent with the phononic
    vibrations characteristic of the specified temperature.

    In other words the system will be equilibrated for an MD run at
    that temperature.

    force_constants should be the matrix as force constants, e.g.,
    as computed by the ase.phonons module.

    Let X_ai be the phonon modes indexed by atom and mode, w_i the
    phonon frequencies, and let 0 < Q_i <= 1 and 0 <= R_i < 1 be
    uniformly random numbers.  Then

                   1/2
      _     / k T \     ---  1  _             1/2
      R  += | --- |      >  --- X   (-2 ln Q )    cos (2 pi R )
       a    \  m  /     ---  w   ai         i                i
                a        i    i


                   1/2
      _     / k T \     --- _            1/2
      v   = | --- |      >  X  (-2 ln Q )    sin (2 pi R )
       a    \  m  /     ---  ai        i                i
                a        i

    See e.g.:

      http://ollehellman.github.io/program/canonical_configuration.html

    for a derivation.

    If failfast is true, a ValueError will be raised if the
    eigenvalues of the dynamical matrix look suspicious (they should
    be three zeros for translational modes followed by any number of
    strictly positive eigenvalues)."""
    mass_a = atoms.get_masses()

    rminv = (mass_a**-0.5).repeat(3)
    dynamical_matrix = force_constants.copy()
    dynamical_matrix *= rminv[:, None]
    dynamical_matrix *= rminv[None, :]

    w2_s, X_is = np.linalg.eigh(dynamical_matrix)

    if failfast:
        zeros = w2_s[:3]
        worst_zero = np.abs(zeros).max()
        if worst_zero > 1e-3:
            raise ValueError('Translational modes have suspiciously large '
                             'energies; should be close to zero: {}'
                             .format(w2_s[:3]))

#        w2min = w2_s[3:].min()
#        if w2min < 0:
#            raise ValueError('Dynamical matrix has negative eigenvalues '
#                             'such as {}'.format(w2min))

    # First three modes are translational so ignore:
    nw = len(w2_s) - 3
    w_s = np.sqrt(np.abs(w2_s[3:]))
    X_acs = X_is[:, 3:].reshape(len(atoms), 3, nw)

    # We need 0 < P <= 1.0 and not 0 0 <= P < 1.0 for the logarithm
    # to avoid (highly improbable) NaN:
    A_s = np.sqrt(-2.0 * np.log(1.0 - rng.rand(nw)))
    phi_s = 2.0 * np.pi * rng.rand(nw)

    d_ac = (A_s * np.sin(phi_s) / w_s * X_acs).sum(axis=2)
    v_ac = (A_s * np.cos(phi_s) * X_acs).sum(axis=2)

    sqrtkTm_a = np.sqrt(temp / mass_a)
    for quantity in [d_ac, v_ac]:
        quantity *= sqrtkTm_a[:, None]

    atoms.positions += d_ac
    atoms.set_velocities(v_ac)


def em(atoms, cs, temperatures, iterations, alpha, train_size):
    parameter_trajectory = dict()
    print('creating sc')
    sc = StructureContainer(cs)
    original_positions = atoms.positions.copy()
    print('creating 0K model')
    for seed in range(train_size):
        print(f'{seed}/{train_size}', end='\r', flush=True)
        structure = atoms.copy()
        atoms.rattle(seed=seed)
        structure.arrays['displacements'] = \
            atoms.positions - original_positions
        structure.arrays['forces'] = atoms.get_forces()
        atoms.positions = original_positions.copy()
        sc.add_structure(structure)
    print('')
    opt = Optimizer(sc.get_fit_data(), train_size=1.0)
    opt.train()
    parameters_0K = opt.parameters
    for temp in temperatures:
        print('temp = {}'.format(temp))
        params = parameters_0K
        parameter_trajectory[temp] = [params]
        print('running iteration loop')
        for iteration in range(iterations):
            print('{}/{}'.format(iteration, iterations), end='\r', flush=True)
            sc._previous_fcm.set_parameters(params)
            fcs = sc._previous_fcm.get_force_constants()
            fc2 = fcs.get_fc_array(order=2, format='ase')
            sc._structure_list = []
            for _ in range(train_size):
                structure = atoms.copy()
                PhononHarmonics(atoms, temp * u.kB, fc2)
                structure.arrays['displacements'] = \
                    atoms.positions - original_positions
                structure.arrays['forces'] = atoms.get_forces()
                atoms.positions = original_positions.copy()
                sc.add_structure(structure)
            opt = Optimizer(sc.get_fit_data(), train_size=1.0)
            opt.train()
            old_params = params
            params = alpha * opt.parameters + (1 - alpha) * old_params
            parameter_trajectory[temp].append(params)
        parameter_trajectory[temp] = np.array(parameter_trajectory[temp])
        print('')
    return parameter_trajectory
