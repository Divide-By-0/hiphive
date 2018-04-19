'''
Tests phonopy write and read second and third order force constants
'''

import numpy as np
import os
import tempfile

from hiphive.io.phonopy import (write_phonopy_fc2,
                                read_phonopy_fc2,
                                write_phonopy_fc3,
                                read_phonopy_fc3)


tol = 1e-10
Natoms = 48

fc2_old = np.random.random((Natoms, Natoms, 3, 3))
fc3_old = np.random.random((Natoms, Natoms, Natoms, 3, 3, 3))

with tempfile.TemporaryDirectory() as test_dir:

    # Write and read fc2 to FORCE CONSTANT format
    fc2_filename = os.path.join(test_dir, 'FORCE_CONSTANTS')
    write_phonopy_fc2(fc2_filename, fc2_old)
    fc2_new = read_phonopy_fc2(fc2_filename)
    assert fc2_new.shape == fc2_old.shape, 'oi_phonopy_fc2, shape mismatch'
    assert np.linalg.norm(fc2_new - fc2_old) < tol, 'oi_phonopy_fc2, big error'

    # Write and read fc2 to hdf5 file
    fc2_filename = os.path.join(test_dir, 'fc2.hdf5')
    write_phonopy_fc2(fc2_filename, fc2_old)
    fc2_new = read_phonopy_fc2(fc2_filename)
    assert fc2_new.shape == fc2_old.shape, \
        'oi_phonopy_fc2_hdf5, shape mismatch'
    assert np.linalg.norm(fc2_new - fc2_old) < tol, \
        'oi_phonopy_fc2_hdf5, big error'

    # Write and read fc3 to hdf5 file
    fc3_filename = os.path.join(test_dir, 'fc3.hdf5')
    write_phonopy_fc3(fc3_filename, fc3_old)
    fc3_new = read_phonopy_fc3(fc3_filename)
    assert fc3_new.shape == fc3_old.shape, \
        'oi_phonopy_fc3_hdf5, shape mismatch'
    assert np.linalg.norm(fc3_new - fc3_old) < tol, \
        'oi_phonopy_fc3_hdf5, big error'
