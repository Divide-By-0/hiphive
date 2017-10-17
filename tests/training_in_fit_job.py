'''Test for the restart feature'''

from hiphive import HiPhive, ForceConstantPotential
from ase.build import bulk
from ase.calculators.emt import EMT


tolerance = 1e-8

# dummy reference data
atoms = bulk('Al', cubic=True).repeat(2)
ideal_positions = atoms.positions.copy()
atoms[0].position += [0.1, 0.0, 0.0]
atoms.set_calculator(EMT())
forces = atoms.get_forces()
atoms.new_array('forces', forces)
displacements = atoms.positions - ideal_positions
atoms.new_array('displacements', displacements)
atoms.positions = ideal_positions

# fit job
prim = bulk('Al')
fcp = ForceConstantPotential(prim, [6.0])
hp = HiPhive(fcp)
hp.add_structure(atoms)
hp.update_fit_data()

# test different training methods
reference = {}
reference['least-squares'] = {'training-RMSE': 0.0025141464625333941,
                              'params': [1.63319939e-02, 6.68068700e-02,
                                         -6.20217446e-01, 2.72199844e-06,
                                         4.46489634e-17, 9.69790786e-05,
                                         -6.40202726e-04, 4.68717309e-03,
                                         -8.23383561e-17, 2.13961113e-02,
                                         2.81635341e-02, -1.03416737e-02]}
reference['brr'] = {'training-RMSE': 0.002514632347428231,
                    'params': [1.59556019e-02, 6.68038268e-02,
                               -6.18164526e-01, -8.24278533e-05,
                               -3.71526077e-13, -7.24608668e-05,
                               -6.40195435e-04, 3.99421058e-03,
                               -1.68562504e-13, 2.10117716e-02,
                               2.80591547e-02, -1.05018378e-02]}
reference['lasso'] = {'training-RMSE': 0.0025154029944808925,
                      'params': [1.64148554e-02, 6.67588695e-02,
                                 -6.16889732e-01, 9.26415228e-06,
                                 0.00000000e+00, 1.91718770e-04,
                                 -4.89151076e-04,   2.63539922e-03,
                                 -9545599710000.0, 1.89804068e-02,
                                 2.81242495e-02,  -9.52063810e-03]}
reference['ardr'] = {'training-RMSE': 0.0025282933134831613,
                     'params': [1.31317523e-02, 6.67811475e-02,
                                -6.16609528e-01, 1.51273030e-04,
                                -7.29638421e-16, 2.63694035e-04,
                                -5.51648371e-04, 8.12334574e-04,
                                -1.50081690e-14, 1.93778894e-02,
                                2.78165192e-02, -5.17074824e-03]}

for method in sorted(reference):
    print('method: {}'.format(method))
    res = hp.train(method=method)
    for key, refvalue in sorted(reference[method].items()):
        value = res[key]
        if key == 'training-RMSE':
            assert value < 2.0 * refvalue, \
                'Training RMSE failed test: {}\n {}\n {}'.format(key, value,
                                                                 refvalue)
#        elif key == 'params':
#            for v, v0 in zip(value, refvalue):
#                if abs(v0) < tolerance:
#                    continue
#                assert abs(v - v0) / v0 < tolerance, \
#                    'Value (array) does not match:' \
#                    ' {}\n {}\n {}'.format(key, value, refvalue)
