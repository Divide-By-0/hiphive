'''
Test for sum rules being correctly enforced
'''

import numpy as np
from ase.build import bulk
from hiphive import HiPhive, ForceConstantPotential

cutoffs = [4.1, 4.1]

# setup structures
structures = {}
structures['fcc'] = bulk('Al', 'fcc', a=4.05).repeat(3)
structures['diamond'] = bulk('Si', 'diamond', a=5.4, cubic=True).repeat(2)
structures['rocksalt'] = bulk('NaCl', 'rocksalt', a=5.6, cubic=True).repeat(2)

for structure, atoms in structures.items():

    # setup FCP HiPhive
    fcp = ForceConstantPotential(atoms, cutoffs)
    hp = HiPhive(fcp)
    irr_params = np.random.random((hp.get_irreducible_parameters().shape))
    hp.set_irreducible_parameters(irr_params)
    fc_array_dict = hp.get_force_constants(atoms, format='arrays')
    fc2 = fc_array_dict[2]
    fc3 = fc_array_dict[3]

    # Second order translational sum rule
    # sum_j Phi_ij = 0 , all i
    for i in range(len(atoms)):
        phi_sum = np.zeros((3, 3))
        for j in range(len(atoms)):
            phi_sum += fc2[(i, j)]
        assert np.linalg.norm(phi_sum) < 1e-10, \
            '{}: Second order sum rule Phi_({},j), {}'.format(
                structure, i, phi_sum)

    # Third order translational sum rule
    # sum_k Phi_ijk = 0 , all i,k
    for i in range(len(atoms)):
        for j in range(len(atoms)):
            phi_sum = np.zeros((3, 3, 3))
            for k in range(len(atoms)):
                phi_sum += fc3[(i, j, k)]
            assert np.linalg.norm(phi_sum) < 1e-10, \
                '{}: Third order sum rule Phi_({},{},k), {}'.format(
                    structure, i, j, phi_sum)
