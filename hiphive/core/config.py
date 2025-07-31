# This module contains the various variables used as tolerances and similar
# throughout the code in the core functionality.


class config:
    class eigensymmetries:
        rotation_integer_tolerance = 1e-12
        method = 'iterative'
        crystal_symmetries = True

        class iterative:
            zero_tolerance = 1e-12
            simplify = True
            simplify_tolerance = None
            method = 'symbolic'


integer_tolerance: float = 1e-12
"""This is the tolerance used when the rotation matrices and similar are tested
if they are integers.
"""

eigentensor_compress_mode: str = None
""" For each symmetry, the constraint matrix can be reduced to square
again. This can be done either by `'symbolic'`, `'numeric'` or not at all
(`None`). Default is `None` since the matrix is often small enough to fit
in memory.
"""

eigentensor_simplify_before_compress: bool = False
"""If this is `True`, before every symbolic compression the values will be
simplified by sympy, potentially turning them into exact rational or
irrational numbers. This can be useful for systems with non-integer
rotation matrices in cartesian coordinates, e.g., hcp. The main purpose is
to make the rref more stable against repeating rounding errors.
"""

eigentensor_simplify_before_last_compress: bool = False
""" If non compress was used during construction but used before solving.
"""

eigentensor_compress_before_solve: str = None
"""If the compress_mode is `None` the constraint matrix might be compressed
right before the :func:`nullspace()` solver.
Possible values are `'numeric'`, `'symbolic'`, `None`.
"""

eigentensor_simplify_before_solve: bool = True
"""This might make the :func:`nullspace()` solver more stable.
"""

eigentensor_solve_mode: str = 'symbolic'
"""
Possible values are `'symbolic'`, `'numeric'`.
"""

sum_rule_constraint_mode: str = 'symbolic'
"""
Possible values are `'symbolic'`, `'numeric'`.
"""

sum_rule_constraint_simplify: bool = True
"""
Possible values are `True`, `False`.
"""

constraint_vectors_simplify_before_compress: bool = True
"""
Possible values are `True`, `False`.
"""

constraint_vectors_compress_mode: str = 'symbolic'
"""
Possible values are `'symbolic'`, `'numeric'`, `None`.
"""

constraint_vectors_simplify_before_solve: bool = True
"""
Possible values are `True`, `False`.
"""

constraint_vectors_solve_mode: str = 'symbolic'
"""
Possible values are `'symbolic'`, `'numeric'`.
"""
