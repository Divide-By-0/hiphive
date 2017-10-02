class Orbit:
    def __init__(self):
        self.orientation_families = []
        self.eigensymmetries = []
        self.eigentensors = []
        self.parameters = []

    @property
    def prototype_index(self):
        return self.orientation_families[0].cluster_indices[0]
