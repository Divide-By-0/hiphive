'''
Helper functions for reading and writing objects to files
'''

import pickle
import tempfile
import numpy as np


def dump_numpy_array_into_tar(tar_file, arcname, array):
    ''' Write numpy array into existing tarfile using numpy.save'''

    temp_file = tempfile.TemporaryFile()
    np.save(temp_file, array)
    temp_file.seek(0)
    tar_info = tar_file.gettarinfo(arcname=arcname, fileobj=temp_file)
    tar_file.addfile(tar_info, temp_file)
    temp_file.close()


def dump_object_into_tar(tar_file, arcname, obj):
    ''' Write object into existing tar file using pickle '''
    temp_file = tempfile.TemporaryFile()
    pickle.dump(obj, temp_file)
    temp_file.seek(0)
    tar_info = tar_file.gettarinfo(arcname=arcname, fileobj=temp_file)
    tar_file.addfile(tar_info, temp_file)
    temp_file.close()


def read_numpy_array_from_tar(tar_file, arcname):
    ''' Read numpy array from a tar file '''
    temp_file = tempfile.TemporaryFile()
    temp_file.write(tar_file.extractfile(arcname).read())
    temp_file.seek(0)
    array = np.load(temp_file)
    temp_file.close()
    return array
