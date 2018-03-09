from hiphive.core.cluster_space import ClusterSpace
from hiphive.core.structure_container import StructureContainer
from hiphive.core.force_constant_potential import ForceConstantPotential
from hiphive.core.force_constants import ForceConstants
from hiphive.core.core_config import core_config


'''
hiPhive module.
'''

__project__ = 'hiPhive'
__description__ = 'High-order force constants for the masses'
__long_description__ = '''hiPhive is a tool for efficiently extracting
 high-order force constants from atomistic
 simulations, most commonly density functional
 theory calculations'''
__authors__ = ['Fredrik Eriksson',
               'Erik Fransson',
               'Paul Erhart']
__copyright__ = '2018'
__license__ = 'MIT'
__credits__ = ['Fredrik Eriksson',
               'Erik Fransson',
               'Paul Erhart']
__version__ = '0.1.2'
__all__ = ['ClusterSpace',
           'StructureContainer',
           'ForceConstantPotential',
           'ForceConstants',
           'core_config']
__maintainer__ = 'The hiPhive developers team'
__email__ = 'hiphive@materialsmodeling.org'
__status__ = 'beta-version'
__url__ = 'http://hiphive.materialsmodeling.org/'
