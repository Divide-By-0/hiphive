'''
Test the save/load functionality for the cluster space object.
'''
import hiphive
from ase.build import bulk
import tempfile


prim = bulk('Ti')
cutoffs = [5, 5]

for sum_rules in [True, False]:
    cs_original = hiphive.ClusterSpace(prim, cutoffs, sum_rules=sum_rules)
    temp_file = tempfile.TemporaryFile()
    cs_original.write(temp_file)

    temp_file.seek(0)
    cs_loaded = hiphive.ClusterSpace.read(temp_file)

    assert str(cs_original) == str(cs_loaded), \
        'Loaded ClusterSpace object appears different from original'
