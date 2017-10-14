class Orbit:
    '''This class serves as a container for storing data pertaining to one
    orbit.
    '''

    def __init__(self):
        self.orientation_families = []
        self.eigensymmetries = []
        self.eigentensors = []
        self.parameters = []

    @property
    def prototype_index(self):
        '''int : index of cluster that serves as prototype for this orbit'''
        return self.orientation_families[0].cluster_indices[0]
