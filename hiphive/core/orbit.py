# Contains the Orbit class which hold onformation about equivalent clusters

import pickle
import tarfile
import tempfile
import numpy as np
from hiphive.core.orientation_family import OrientationFamily
from hiphive.io.read_write_files import add_items_to_tarfile_hdf5, \
    add_items_to_tarfile_pickle, add_list_to_tarfile_custom
from hiphive.io.read_write_files import read_items_hdf5, read_items_pickle, \
    read_list_custom


class Orbit:
    """This class serves as a container for storing data pertaining to an orbit

    Attributes
    ----------
    orientation_families : list of OrientationFamily objs
        The orientation families of the orbit
    eigensymmetries : list of tuples
        Each eigensymmetry correspond to a pair where the first index is the
        symmetry and the second is the permutation
    eigentensors : list of NumPy arrays
        The decomposition of the force constant into symmetry elements
    """

    # TODO: Make properties of the parameters
    def __init__(self):
        self.orientation_families = []
        self.eigensymmetries = []
        self.eigentensors = []

    @property
    def prototype_index(self):
        """int : index of cluster that serves as prototype for this orbit

        In the code the first symmetry is always the identity so the first
        orientation family should always correspond to the prototype"""
        return self.orientation_families[0].cluster_indices[0]

    def write(self, f):
        """Write a Orbit instance to a file.

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to write to (file object)
        """

        if isinstance(f, str):
            tar_file = tarfile.open(mode='w', name=f)
        else:
            tar_file = tarfile.open(mode='w', fileobj=f)

        # add eigentensors as NumPy array
        items_hdf5 = dict(eigentensors=np.array(self.eigentensors),
                          )
        add_items_to_tarfile_hdf5(tar_file, items_hdf5, 'eigentensors')

        # add eigensymmetries as list
        items_pickle = dict(eigensymmetries=self.eigensymmetries,
                            order=self.order, radius=self.radius,
                            maximum_distance=self.maximum_distance)
        add_items_to_tarfile_pickle(tar_file, items_pickle, 'attributes')

        # add orientation families
        add_list_to_tarfile_custom(tar_file, self.orientation_families,
                                   'orientation_families')
        tar_file.close()

    def write2(self, fileobj):
        """Write a Orbit instance to a file.

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to load from (file object)
        """
        tar_file = tarfile.open(mode='w', fileobj=fileobj)

        eigentensors = np.array(self.eigentensors)
        temp_file = tempfile.TemporaryFile()
        np.save(temp_file, eigentensors)
        temp_file.seek(0)
        tar_info = tar_file.gettarinfo(arcname='eigentensors',
                                       fileobj=temp_file)
        tar_file.addfile(tar_info, temp_file)
        temp_file.close()

        temp_file = tempfile.TemporaryFile()
        pickle.dump(self.eigensymmetries, temp_file)
        temp_file.seek(0)
        tar_info = tar_file.gettarinfo(arcname='eigensymmetries',
                                       fileobj=temp_file)
        tar_file.addfile(tar_info, temp_file)
        temp_file.close()

        temp_file_tar = tempfile.TemporaryFile()
        of_tar = tarfile.open(mode='w', fileobj=temp_file_tar)
        for i, of in enumerate(self.orientation_families):
            temp_file = tempfile.TemporaryFile()
            of.write(temp_file)
            temp_file.seek(0)
            tar_info = of_tar.gettarinfo(arcname='of'+str(i),
                                         fileobj=temp_file)
            of_tar.addfile(tar_info, temp_file)
            temp_file.close()
        of_tar.close()

        temp_file_tar.seek(0)
        tar_info = tar_file.gettarinfo(arcname='orientation_families.tar',
                                       fileobj=temp_file_tar)
        tar_file.addfile(tar_info, temp_file_tar)

        meta = {}
        meta['order'] = self.order
        meta['radius'] = self.radius
        meta['maximum_distance'] = self.maximum_distance
        temp_file = tempfile.TemporaryFile()
        pickle.dump(meta, temp_file)
        temp_file.seek(0)
        tar_info = tar_file.gettarinfo(arcname='meta', fileobj=temp_file)
        tar_file.addfile(tar_info, temp_file)
        temp_file.close()

        tar_file.close()

    def read(f):
        """Load a ClusterSpace from file

        Parameters
        ----------
        f : string or file object
            name of input file (string) or stream to load from (file object)
        """

        orb = Orbit()
        if type(f) is str:
            tar_file = tarfile.open(mode='r', name=f)
        else:
            tar_file = tarfile.open(mode='r', fileobj=f)

        # read eigentensors hdf5
        items_hdf5 = read_items_hdf5(tar_file, 'eigentensors')
        orb.eigentensors = [et for et in items_hdf5['eigentensors']]

        # read attributes pickle
        attributes = read_items_pickle(tar_file, 'attributes')
        for name, value in attributes.items():
            orb.__setattr__(name, value)

        # read orientation families
        ofs = read_list_custom(tar_file, 'orientation_families',
                               OrientationFamily.read)
        orb.orientation_families = ofs
        return orb

    def read2(fileobj):
        orb = Orbit()
        tar_file = tarfile.open(mode='r', fileobj=fileobj)

        eigensymmetries = tar_file.extractfile('eigensymmetries')
        orb.eigensymmetries = pickle.load(eigensymmetries)

        eigentensors = tar_file.extractfile('eigentensors')
        temp_file = tempfile.TemporaryFile()
        temp_file.write(eigentensors.read())
        temp_file.seek(0)
        eigentensors = np.load(temp_file)
        orb.eigentensors = [et for et in eigentensors]
        temp_file.close()

        of_tar_file = tar_file.extractfile('orientation_families.tar')
        of_tar_file = tarfile.open(mode='r', fileobj=of_tar_file)
        names = of_tar_file.getnames()
        orb.orientation_families = [None] * len(names)
        for name in names:
            i = int(name[2:])
            of_file = of_tar_file.extractfile(name)
            of = pickle.load(of_file)
            orb.orientation_families[i] = of
            of_file.close()

        meta = tar_file.extractfile('meta')
        meta = pickle.load(meta)
        orb.order = meta['order']
        orb.radius = meta['radius']
        orb.maximum_distance = meta['maximum_distance']

        return orb
