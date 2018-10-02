.. _self_consistent_phonons:
.. highlight:: python
.. index::
   single: Advanced topics; Self consistent phonons


Self consistent phonons
=======================

In this section the basic self consistent phonons module in hiphive will be
highlighted. We use the same example as in the effective harmonic models
tutorial (link here) i.e. Nickel FCC with an EMT calculator as reference
potential.

The self consistent phonons is run for 200, 500, 800, 1100 and 1400K. The
phonon dispersion is constructed for each temperature and a clear yet small
temperature dependency can be seen.

.. figure:: _static/self_consistent_phonons.svg

    Convergence of the harmonic parameters as a function of iterations (left) in the
    self consistent phonon algorithm for 1400K. Phonon
    dispersions for different temperatures (right).



Source code
-----------

.. |br| raw:: html

   <br />

.. container:: toggle

    .. container:: header

       Prepare data |br|
       ``tutorial/advanced/self_consistent_phonons/run_self_consistent_phonons.py``

    .. literalinclude:: ../../../tutorial/advanced/anharmonic_energy_surface/prepare_data.py
