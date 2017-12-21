'''
Module for generating displaced structures

TODO
----
Add harmonic phonon eigenmode displacement method
'''

from hiphive.structure_generation.rattle import \
    get_mc_rattled_structures, get_rattled_structures

__all__ = ['get_mc_rattled_structures', 'get_rattled_structures']
