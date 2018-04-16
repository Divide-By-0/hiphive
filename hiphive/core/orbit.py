# Contains the Orbit class which hold onformation about equivalent clusters

import pickle
import tarfile
import tempfile
import numpy as np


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

    def write2(self, f):
        """Write a StructureContainer instance to a file.

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to write to (file object)
        """

        if isinstance(f, str):
            tar_file = tarfile.open(mode='w', name=f)
        else:
            tar_file = tarfile.open(mode='w', fileobj=f)

    def write(self, fileobj):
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

    def read(fileobj):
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
