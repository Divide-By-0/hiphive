.. _tutorial_fcp_basics:
.. highlight:: python
.. index::
   single: Tutorial; Basic FCP construction

Basics of FCP construction
==========================

This section demonstrates the most basic approach to obtaining force constants
(FCs). We will construct a second-order :term:`force constant potential` (FCP)
for FCC Al and compare the results with data obtained using `phonopy
<https://atztogo.github.io/phonopy/>`_.

Before we can start we need to import the :program:`HiPhive`
module along with some functions from `ASE <https://wiki.fysik.dtu.dk/ase>`_.

.. literalinclude:: ../../../../tutorial/1_fcp_basics.py
   :end-before: # End import


Setup
-----

In the first step we set up a FCP (:class:`ForceConstantPotential
<hiphive.ForceConstantPotential>`) for aluminum including second-order force
constant (FC) terms up to a cutoff radius of 6.0 Å, i.e. the fourth nearest
neighbor shell. Then we use the FCP to initialize a :class:`HiPhive
<hiphive.HiPhive>` object, which will serve as a container for our fit data
and a simplified interface for training the FCP.

.. literalinclude:: ../../../../tutorial/1_fcp_basics.py
   :start-after: # Start setup
   :end-before: # End setup


Training
--------

Now we are in a position to train the FCP. To this end, we add the first
structure from our reference database using the :func:`add_structure
<hiphive.HiPhive.add_structure>` function, after which we call the
:func:`update_fit_data <hiphive.HiPhive.update_fit_data>` function to trigger
the computation of the fit matrices. Finally, we can train the FCP by calling
the :func:`train <hiphive.HiPhive.train>` function.

.. literalinclude:: ../../../../tutorial/1_fcp_basics.py
   :start-after: # Start training
   :end-before: # End training

By default the :func:`train <hiphive.HiPhive.train>` function uses a standard
least squares optimization algorithm. The following sections will demonstrate
how to use more advanced algorithms but for the task at hand the most simple
approach is sufficient.


Analysis
--------

We can now inspect the FCP. To obtain a simple overview of the clusters/orbits
included and the associated force constant tensors we can use the
:func:`show_orbits <hiphive.HiPhive.show_orbits>` function.

.. literalinclude:: ../../../../tutorial/1_fcp_basics.py
   :start-after: # Start show_fcs
   :end-before: # End show_fcs

This yields::

  order: 2  size: 0.000  prototype: (0, 0)  trace: 9.623153890909105
  order: 2  size: 2.864  prototype: (0, 10)  trace: -0.8640551090909078
  order: 2  size: 4.050  prototype: (0, 72)  trace: 0.049043890909085654
  order: 2  size: 4.960  prototype: (0, 79)  trace: 0.018844890909090768
  order: 2  size: 5.728  prototype: (0, 44)  trace: -8.610909090869005e-05

Here, the trace of the individual force constant tensors serves as a measure
for the strength of the interaction. From the data it is apparent that, as
suggested by physical intuition, the strength of the force constants decays
quickly with increasing distance.

Finally, we would like to know how the FCs obtained here compare to the ones
from e.g., `phonopy <https://atztogo.github.io/phonopy/>`_. To this end, we
resort to the reference data for the second-order force constant matrices
:ref:`generated previously <tutorial_prepare_reference_data>`.

.. literalinclude:: ../../../../tutorial/1_fcp_basics.py
   :start-after: # Start comparison_phonopy
   :end-before: # End comparison_phonopy

This yields (partial output)::

  Relative error 4.5426921577307626e-05
  ...
  HiPhive: (0, 10)
  [[ 0.002 -0.009 -0.005]
   [-0.009  0.015  0.009]
   [-0.005  0.009  0.002]]
  phonopy: (0, 10)
  [[ 0.002 -0.009 -0.005]
   [-0.009  0.015  0.009]
   [-0.005  0.009  0.002]]
  ...

The two force constant matrices are indeed practically identical. It is
important to recall here that the structure used for fitting mimics exactly
the displacement pattern used to
:ref:`generate the reference data <comment_displacement_pattern>`.


Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in `tutorial/1_fcp_basics.py`.

    .. literalinclude:: ../../../../tutorial/1_fcp_basics.py
