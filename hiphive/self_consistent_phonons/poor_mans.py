import numpy as np
from hiphive.force_constant_model import ForceConstantModel
from hiphive import StructureContainer
from hiphive.fitting import Optimizer
from hiphive.utilities import prepare_structures
from hiphive.structure_generation import generate_rattled_structures, \
                                         generate_phonon_rattle_structures
from hiphive.io.logging import logger


# Make poor man shut up
logger = logger.getChild('self_consistent_phonons')
logger.level = 30


def poor_mans_scp(atoms_ideal, calc, cs, T, alpha, n_iterations, n_structures,
                  parameters_start=None):
    """

    Parameters
    ----------
    atoms_ideal : ASE Atoms
        ideal atoms
    calc : ASE Calculator
        calculator to be used as reference potential
    cs : ClusterSpace
        clusterspace to project the reference potential on to
    T : float
        temperature in K
    alpha : float
        stepsize in optimization algorithm
    n_iterations : int
        number of iterations in poor mans
    n_structures : int
        number of structures to use when fitting
    parameters_start : array-like
        parameters from which to start the optimization
    """

    if not 0 < alpha <= 1:
        raise ValueError('alpha must be between 0.0 and 1.0')

    if max(cs.cutoffs.orders) != 2:
        raise ValueError('ClusterSpace must be second order')

    # initialize things
    sc = StructureContainer(cs)
    fcm = ForceConstantModel(atoms_ideal, cs)

    # generate initial model
    if parameters_start is None:
        print('Creating initial model')
        rattled_structures = generate_rattled_structures(
            atoms_ideal, n_structures, 0.03)
        prepare_structures(rattled_structures, atoms_ideal, calc)
        for structure in rattled_structures:
            sc.add_structure(structure)
        opt = Optimizer(sc.get_fit_data(), train_size=1.0)
        opt.train()
        parameters_start = opt.parameters
        sc.delete_all_structures()

    # run poor mans self consistent
    parameters_old = parameters_start.copy()
    parameters_traj = [parameters_old]

    for i in range(n_iterations):
        # generate structures with old model
        print('Iteration {}'.format(i))
        fcm.set_parameters(parameters_old)
        fc2 = fcm.get_force_constants().get_fc_array(order=2, format='ase')
        phonon_rattled_structures = generate_phonon_rattle_structures(
            atoms_ideal, fc2, n_structures, T)
        prepare_structures(phonon_rattled_structures, atoms_ideal, calc)

        # fit new model
        for structure in phonon_rattled_structures:
            sc.add_structure(structure)
        opt = Optimizer(sc.get_fit_data(), train_size=1.0)
        opt.train()
        sc.delete_all_structures()

        # update parameters
        parameters_new = alpha * opt.parameters + (1-alpha) * parameters_old
        print('    |x_new| = {:.5f}, |delta x| = {:.8f}'.format(
            np.linalg.norm(parameters_new),
            np.linalg.norm(parameters_old-parameters_new)))
        parameters_traj.append(parameters_new)
        parameters_old = parameters_new

    return parameters_traj
