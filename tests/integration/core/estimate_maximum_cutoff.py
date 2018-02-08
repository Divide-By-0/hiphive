import numpy as np
from ase.build import bulk
from hiphive.core.utilities import estimate_maxmium_cutoff, is_cutoff_allowed

# Simple cubic 3x3x3, theoretical max_cutoff is 2.0
atoms = bulk('Al', 'sc', a=1.0, cubic=True).repeat(3)

# Find maximum cutoff
maximum_cutoff = estimate_maxmium_cutoff(atoms)
assert (maximum_cutoff - 2.0) < 1e-3

# Make sure is_cutoff_allowed works correctly
allowed_cutoffs = np.linspace(0.1, 1.999, 15)
nonallowed_cutoffs = np.linspace(2.001, 4.0, 15)
assert all(is_cutoff_allowed(atoms, c) for c in allowed_cutoffs)
assert all(not is_cutoff_allowed(atoms, c) for c in nonallowed_cutoffs)
