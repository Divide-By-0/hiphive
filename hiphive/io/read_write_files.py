'''
Helper functions for reading and writing objects to files
'''

import h5py
import pickle
import tempfile
import numpy as np


def add_items_to_tarfile_hdf5(tar_file, items, arcname):
    ''' Add items to one hdf5 file '''
    temp_file = tempfile.NamedTemporaryFile()
    hf = h5py.File(temp_file.name)
    for key, value in items.items():
        hf.create_dataset(key, data=value)
    hf.close()
    temp_file.seek(0)
    tar_info = tar_file.gettarinfo(arcname=arcname, fileobj=temp_file)
    tar_file.addfile(tar_info, temp_file)


def add_items_to_tarfile_pickle(tar_file, items):
    ''' Add items by pickling them '''
    for key, value in items.items():
        temp_file = tempfile.TemporaryFile()
        pickle.dump(value, temp_file)
        temp_file.seek(0)
        tar_info = tar_file.gettarinfo(arcname=key+'.pickle', fileobj=temp_file)
        tar_file.addfile(tar_info, temp_file)


def add_items_to_tarfile_custom(tar_file, items):
    ''' Add items assuming they have a custom write function '''
    for key, value in items.items():
        temp_file = tempfile.TemporaryFile()
        value.write(temp_file)
        temp_file.seek(0)
        tar_info = tar_file.gettarinfo(arcname=key, fileobj=temp_file)
        tar_file.addfile(tar_info, temp_file)


def read_items_hdf5(tar_file, arcname):
    ''' Read items from hdf5file inside tar_file '''

    # read hdf5
    temp_file = tempfile.NamedTemporaryFile()
    temp_file.write(tar_file.extractfile(arcname).read())
    temp_file.seek(0)
    hf = h5py.File(temp_file.name, 'r')

    # return
    if len(hf.items()) == 1:
        return list(hf.values())[0][:]
    return {key: value[:] for key, value in hf.items()}


def read_items_pickle(tar_file):
    items = dict()
    for fname in tar_file.getnames():
        if fname.endswith('.pickle'):
            key = fname.rsplit('.', 1)[0]
            items[key] = pickle.load(tar_file.extractfile(fname))
    return items
