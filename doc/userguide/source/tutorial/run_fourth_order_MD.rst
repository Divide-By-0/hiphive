.. _tutorial_molecular_dynamics_simulations:
.. highlight:: python
.. index::
   single: Tutorial; Molecular dynamics simulations

Molecular dynamics simulations
==============================

The objective of this tutorial section is to demonstrate the usage of an FCP
object in a molecular dynamics (MD) simulation. Such simulations can provide
very rich information pertaining to the system including but not limited to
free energies, the lattice thermal conductivity, or phonon lifetimes, fully
accounting for anharmonic effects in the classical limit.

The integration of the equations of motion will be carried out using
functionality provided by `ASE <https://wiki.fysik.dtu.dk/ase/>`_ while
:program:`HiPhive` is used to provide an interaction model in the form of an
ASE calculator object.

Preparations
------------

First a number of parameters are set that define

* the size of the simulation cell (``cell_size``),
* the number of MD steps (``number_of_MD_steps``),
* the time step in fs (``time_step``),
* the temperatures at which MD simulations will be carried out (``temperatures``),
* the frequency at which configurations will be written to disk (``dump_interval``), and
* the names of the output files (``log_file`` and ``traj_file``)

.. literalinclude:: ../../../../tutorial/basic/5_run_fourth_order_MD.py
   :end-before: # set up supercell

Next we prepare a supercell.

.. literalinclude:: ../../../../tutorial/basic/5_run_fourth_order_MD.py
   :start-after: # set up supercell
   :end-before: # get force constant calculator

Then we initialize an ASE calculator object using the FCP prepared
:ref:`previously <tutorial_construct_fcp>`. To this end, we construct the
force constant matrices for the supercell to be used in the MD simulations
using the :func:`ForceConstantPotential.get_force_constants
<hiphive.ForceConstantPotential.get_force_constants>` function, which are
subsequently used to initialize an ASE calculator via the
:class:`ForceConstantCalculator <hiphive.ForceConstantCalculator>` class.

.. literalinclude:: ../../../../tutorial/basic/5_run_fourth_order_MD.py
   :start-after: # get force constant calculator
   :end-before: # run molecular dynamics simulations

MD simulations
--------------

We are ready to carry out MD simulations using the functionality provided by
`ASE <https://wiki.fysik.dtu.dk/ase/>`_. The :class:`ForceConstantCalculator
<hiphive.ForceConstantCalculator>` is attached to the supercell structure, an
integrator that samples Langevin dynamics is initialized, and the output is
prepared. Finally, the atomic velocities are initialized and the MD simulation
is run

.. literalinclude:: ../../../../tutorial/basic/5_run_fourth_order_MD.py
   :start-after: # run molecular dynamics simulations
   :end-before: # compute mean-square displacement from MD trajectories

Once the MD simulations have concluded the mean-square displacements (MSDs) are
computed.

.. literalinclude:: ../../../../tutorial/basic/5_run_fourth_order_MD.py
   :start-after: # compute mean-square displacement from MD trajectories

These values can now be compared with the :ref:`results obtained in the
harmonic approximation <tutorial_harmonic_msds>`::

  Molecular dynamics simulations based on FCP
  -------------------------------------------
  T =  600    msd = 0.02146 A**2
  T = 1200    msd = 0.04700 A**2

  Harmonic approximation based on FCP
  -------------------------------------------
  T =  600 K  MSD = 0.02550 A**2
  T = 1200 K  MSD = 0.05049 A**2

This comparison reveals that *in this case* the harmonic approximation
systematically overestimates the MSDs. This is further illustrated by the
figure below. Note that dependent on the system at hand the harmonic
approximation can either over *and* underestimate the MD result, where the
latter fully accounts for anharmonic in the classical limit. The latter
is reached in the present case at 500 K [#f1]_.

.. figure:: _static/msds_nickel.svg

  Distribution of forces for structures obtained by molecular dynamics (MD)
  simulation, standard rattle, as well as the Monte Carlo rattle procedure
  implemented by the :func:`generate_mc_rattled_structures
  <hiphive.structure_generation.generate_mc_rattled_structures>` function.


.. rubric:: Footnotes

.. [#f1] The :ref:`highest phonon frequency <tutorial_phonon_dispersion>` is
         about 10 THz or 41 meV, which is equivalent to  approximately 500 K.

Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in
       ``tutorial/basic/5_run_fourth_order_MD.py``

    .. literalinclude:: ../../../../tutorial/basic/5_run_fourth_order_MD.py
