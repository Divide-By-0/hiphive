from hiphive import ClusterSpace
from ase.build import bulk


cs = ClusterSpace(bulk('Al'), [5.0])

assert cs.spacegroup == 'Fm-3m (225)'
