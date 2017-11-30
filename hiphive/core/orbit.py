import pickle
import tarfile
import tempfile
import numpy as np

class Orbit:
    '''This class serves as a container for storing data pertaining to an orbit

    Attributes
    ----------
    orientation_families : list of OrientationFamily objs
        The orientation families of the orbit
    eigensymmetries : list of tuples
        Each eigensymmetry correspond to a pair where the first index is the
        symmetry and the second is the permutation
    eigentensors : list of ndarrays
        The decomposition of the force constant into symmetry elements
    '''

    def __init__(self):
        self.orientation_families = []
        self.eigensymmetries = []
        self.eigentensors = []

    @property
    def prototype_index(self):
        '''int : index of cluster that serves as prototype for this orbit

        In the code the first symmetry is always the identity so the first
        orientation family should always correspond to the prototype'''
        return self.orientation_families[0].cluster_indices[0]

    def save(self, fileobj):
        tar_file = tarfile.open(mode='w', fileobj=fileobj)
        
        eigentensors = np.array(self.eigentensors)
        temp_file = tempfile.TemporaryFile()
        np.save(temp_file, eigentensors)
        temp_file.seek(0)
        tar_info = tar_file.gettarinfo(arcname='eigentensors',
                                       fileobj=temp_file)
        tar_file.addfile(tar_info, temp_file)

        temp_file = tempfile.TemporaryFile()
        pickle.dump(self.eigensymmetries, temp_file)
        temp_file.seek(0)
        tar_info = tar_file.gettarinfo(arcname='eigensymmetries',
                                       fileobj=temp_file)
        tar_file.addfile(tar_info, temp_file)

        temp_file_tar = tempfile.TemporaryFile()
        of_tar = tarfile.open(mode='w', fileobj=temp_file_tar)
        for i, of in enumerate(self.orientation_families):
            temp_file = tempfile.TemporaryFile()
            of.save(temp_file)
            temp_file.seek(0)
            tar_info = of_tar.gettarinfo(arcname='of'+str(i),
                                         fileobj=temp_file)
            of_tar.addfile(tar_info, temp_file)
        of_tar.close()

        temp_file_tar.seek(0)
        tar_info = tar_file.gettarinfo(arcname='orientation_families.tar',
                                       fileobj=temp_file_tar)
        tar_file.addfile(tar_info, temp_file_tar)
        tar_file.close()

    def load(fileobj):
        orb = Orbit()
        tar_file = tarfile.open(mode='r', fileobj=fileobj)

        eigentensors = tar_file.extractfile('eigentensors')
        eigentensors = np.load(eigentensors)
        orb.eigentensors = [et for et in eigentensors]

        eigensymmetries = tar_file.extractfile('eigensymmetries')
        orb.eigensymmetries = pickle.load(eigensymmetries)

        tar_file = tar_file.extractfile('orientation_families.tar')
        names = tar_file.getnames()
        orb.orientation_families = [None] * len(names)
        for name in names:
            i = int(name[-1])
            of = tar_file.extractfile(name)
            of = pickle.load(of)
            orb.orientation_families[i] = of
