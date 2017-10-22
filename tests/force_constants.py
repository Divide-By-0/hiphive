import numpy as np
from numpy.linalg import norm
from hiphive import ForceConstants

TOL = 1e-8

fc2 = np.random.random((3, 3))
fc3 = np.random.random((3, 3, 3))
fc4 = np.random.random((3, 3, 3, 3))

fc_dict = dict()
fc_dict[(0, 1)] = fc2
fc_dict[(0, 1, 2)] = fc3
fc_dict[(0, 1, 2, 3)] = fc4

fcs = ForceConstants(fc_dict)


# check get_item
assert norm(fcs[(0, 1)] - fc2) < TOL
assert norm(fcs[(0, 1, 2)] - fc3) < TOL
assert norm(fcs[(0, 1, 2, 3)] - fc4) < TOL

assert norm(fcs[(1, 0)] - fc2.transpose([1, 0])) < TOL
assert norm(fcs[(2, 1, 0)] - fc3.transpose([2, 1, 0])) < TOL
assert norm(fcs[(3, 2, 1, 0)] - fc4.transpose([3, 2, 1, 0])) < TOL


# get fc_dict
fc_dict_new = fcs.get_fc_dict()

for cluster, fc in fc_dict.items():
    assert norm(fc_dict_new[cluster] - fc) < TOL


# get fc_array
fc_array2 = fcs.get_fc_array(order=2)
fc_array3 = fcs.get_fc_array(order=3)
fc_array4 = fcs.get_fc_array(order=4)

assert norm(fc_array2[(0, 1)] - fc_dict[(0, 1)]) < TOL
assert norm(fc_array3[(0, 1, 2)] - fc_dict[(0, 1, 2)]) < TOL
assert norm(fc_array4[(0, 1, 2, 3)] - fc_dict[(0, 1, 2, 3)]) < TOL
