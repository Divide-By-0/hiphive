"""
Test the save/load functionality for the cluster space object.
"""

import tempfile

from ase.build import bulk
from hiphive import ClusterSpace

prim = bulk('Ti')
cutoffs = [5, 5]

for sum_rules in [True, False]:
    cs_original = ClusterSpace(prim, cutoffs, sum_rules=sum_rules)
    temp_file = tempfile.TemporaryFile()
    cs_original.write(temp_file)

    temp_file.seek(0)
    cs_loaded = ClusterSpace.read(temp_file)

    assert str(cs_original) == str(cs_loaded), \
        'Loaded ClusterSpace object appears different from original'
