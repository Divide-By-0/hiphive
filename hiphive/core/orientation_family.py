class OrientationFamily:
    '''A container for storing information for a "family of orientations".
    Todo
    ----
    Explain the term "orientation family".
    '''
    def __init__(self, symmetry_index=None):
        self.symmetry_index = symmetry_index
        self.cluster_indices = []
        self.permutation_indices = []
