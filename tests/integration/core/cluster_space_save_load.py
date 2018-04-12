'''
Test the save/load functionality for the cluster space object.
'''
import hiphive
from ase.build import bulk
import tempfile


prim = bulk('Ti')
cutoffs = [5, 5]

cs_original = hiphive.ClusterSpace(prim, cutoffs, sum_rules=False)
temp_file = tempfile.TemporaryFile()
cs_original.save_to_file(temp_file)

temp_file.seek(0)
cs_loaded = hiphive.ClusterSpace.load_from_file(temp_file)

assert str(cs_original) == str(cs_loaded), \
    'Loaded ClusterSpace object appears different from original'
