.. _tutorial_harmonic_thermal_properties:
.. highlight:: python
.. index::
   single: Tutorial; Thermal properties in the harmonic approximation

Thermal properties in the harmonic approximation
================================================

This section of the tutorial demonstrates how an existing FCP can be employed
in conjunction with `phonopy <https://atztogo.github.io/phonopy/>`_ to analyze
the thermal properties of a material in the harmonic approximation.

Note that this analysis by definition invokes only the second-order force
constants and primarily relies on `phonopy
<https://atztogo.github.io/phonopy/>`_.


Preparations
------------

First a number of parameters are defined that influence the subsequent
analysis. They have been moved to the top for clarity and convenience.

.. literalinclude:: ../../../../tutorial/basic/3_compute_harmonic_thermal_properties.py
   :end-before: # get force constants

Next we load the FCP generated :ref:`previously <tutorial_construct_fcp>` from
a file using the :func:`ForceConstantPotential.load_from_file
<hiphive.ForceConstantPotential.load_from_file>` function. Then we define the
primitive structure (``prim``) and the supercell (``atoms_dim``), for which we
want to set up the second-order force constant matrix (:math:`\Phi_{ij}`). The
latter is generated using the :func:`ForceConstantPotential.get_force_constants
<hiphive.ForceConstantPotential.get_force_constants>` method.

.. literalinclude:: ../../../../tutorial/basic/3_compute_harmonic_thermal_properties.py
   :start-after: # get force constants
   :end-before: # run phonopy

This concludes the part that involves :program:`HiPhive`.


Harmonic analysis
-----------------

Now we can invoke `phonopy <https://atztogo.github.io/phonopy/>`_ to conduct an
analysis of thermal properties (her the mean-square displacement) and the
phonon dispersion. After generating a :class:`PhonopyAtoms` object that
represents the primitive structure, we initialize a :class:`Phonopy` object,
and assign it the force constant matrix generated previously.

.. literalinclude:: ../../../../tutorial/basic/3_compute_harmonic_thermal_properties.py
   :start-after: # run phonopy
   :end-before: # get mean square displacements

.. _tutorial_harmonic_msds:

Mean-square displacements
^^^^^^^^^^^^^^^^^^^^^^^^^

Next using the :class:`Phonopy` object, we can extract the mean-square
displacement at several temperatures.

.. literalinclude:: ../../../../tutorial/basic/3_compute_harmonic_thermal_properties.py
   :start-after: # get mean square displacements
   :end-before: # FCC q-point paths

This yields::

    T =  300 K    MSD = 0.01326 A**2
    T =  600 K    MSD = 0.02550 A**2
    T =  900 K    MSD = 0.03797 A**2
    T = 1200 K    MSD = 0.05049 A**2

In the :ref:`molecular dynamics (MD) tutorial section
<tutorial_molecular_dynamics_simulations>` these data are compared
with MD results.
    
.. _tutorial_phonon_dispersion:

Phonon dispersion
^^^^^^^^^^^^^^^^^

It is equally straightforward to extract the phonon dispersion. After one has
defined a path through the Brillouin zone (BZ) this only requires two lines of
code thanks to `phonopy <https://atztogo.github.io/phonopy/>`_.

.. literalinclude:: ../../../../tutorial/basic/3_compute_harmonic_thermal_properties.py
   :start-after: # FCC q-point paths
   :end-before: # plot dispersion

Finally, we can plot the phonon dispersion using `matplotlib
<https://matplotlib.org/>`_.

.. literalinclude:: ../../../../tutorial/basic/3_compute_harmonic_thermal_properties.py
   :start-after: # plot dispersion

This yields the following dispersion, which is virtually indistinguishable from
the dispersion one obtains when using the EMT calculator directly.

.. figure:: _static/phonon_dispersion_nickel.svg

  Phonon dispersion of FCC nickel according to a force constant potential
  constructed using input data generated using an EMT potential.


Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in
       ``tutorial/basic/3_compute_harmonic_thermal_properties.py``

    .. literalinclude:: ../../../../tutorial/basic/3_compute_harmonic_thermal_properties.py
