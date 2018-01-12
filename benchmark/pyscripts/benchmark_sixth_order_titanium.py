import time
import os
import logging
from ase.io import read
from hiphive import ClusterSpace
from hiphive.core.force_constant_model import ForceConstantModel
from hiphive.io.logging import logger, set_config


def build_cluster_space(atoms, cutoffs):
    cs = ClusterSpace(atoms, cutoffs)
    return cs


def build_force_constant_model(supercell, cs):
    fcm = ForceConstantModel(supercell, cs)
    return fcm


def compute_fit_matrix(fcm, displacements):
    M = fcm.get_fit_matrix(displacements)
    return M


if __name__ == '__main__':

    # logfile name
    name = os.path.basename(__file__).replace('.py', '')
    date_time = time.strftime("%Y-%m-%d-%H.%M")
    log_file = 'logs/{}_{}'.format(name, date_time)
    set_config(log_file)

    # formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s.%(msecs)03d      %(message)s',datefmt='%Y-%m-%d %H:%M:%S')
    logger.handlers[1].setFormatter(formatter)

    # setup
    atoms = read('structures/Ti_6x6x6_rattled.extxyz')
    displacements = atoms.get_array('displacements')
    cutoffs = [3.0]

    # ClusterSpace
    logger.info('Starting to build ClusterSpace')
    logger.info('-'*50)
    cs, cs_time = build_cluster_space(atoms, cutoffs)
    logger.info('Finished building ClusterSpace {:12.5f} seconds\n\n'.format(cs_time))

    # ForceConstantModel
    logger.info('Starting to build ForceConstantModel')
    logger.info('-'*50)
    fcm, fcm_time = build_force_constant_model(atoms, cs)
    logger.info('Finished building ForceConstantModel {:12.5f} seconds\n\n'.format(fcm_time))
    
    # Fit Matrix
    fit_matrix, fit_matrix_time = compute_fit_matrix(fcm, displacements)
