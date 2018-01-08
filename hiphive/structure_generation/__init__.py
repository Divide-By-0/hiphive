'''
Module for generating displaced structures

TODO
----
Add harmonic phonon eigenmode displacement method
'''

from hiphive.structure_generation.rattle import \
    generate_mc_rattled_structures, generate_rattled_structures

__all__ = ['generate_mc_rattled_structures', 'generate_rattled_structures']
