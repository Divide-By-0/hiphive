.. _tutorial_setup:
.. highlight:: python
.. index::
   single: Tutorial; Constructing a force constant potential

Constructing a force constant potential
=======================================

This tutorial illustrates how to set up and train a :term:`force constant
potential` (FCP). Before we can start we need to import the :program:`hiPhive` library
along with some functions from ASE as well as numpy.

.. literalinclude:: ../../../../tutorial/setup_fcm.py
   :end-before: # End 0

In the first step we set up a FCP for aluminum including second-order force
constant (FC) terms up to a cutoff radius of 5.2 A (third nearest neighbors)
and third-order terms up to 3.0 (first nearest neighbors).

.. literalinclude:: ../../../../tutorial/setup_fcm.py
   :start-after: # Start 1
   :end-before: # End 1

In order to train the FCP we require reference data. In the present example we
simply use the `effective medium theory (EMT) calculator
<https://wiki.fysik.dtu.dk/ase/ase/calculators/emt.html>`_ contained in ASE.
Note that the following code block does not involve any calls to :program:`hiPhive`
methods. In practical situations the reference data would usually be provided
by :term:`DFT` calculations.

.. literalinclude:: ../../../../tutorial/setup_fcm.py
   :start-after: # Start 2
   :end-before: # End 2

Now we are in a position to fit the FCP. To this end, we first initialize a
:class:`fit job object <fit_job.FitJob>` using the reference data generated
previously.

.. literalinclude:: ../../../../tutorial/setup_fcm.py
   :start-after: # Start 3
   :end-before: # End 3

Then we compute and retrieve the sampling matrix using the
:func:`update_fit_data <fit_job.FitJob.update_fit_data>` and
:func:`get_all_fit_data <fit_job.FitJob.get_all_fit_data>` functions.

.. literalinclude:: ../../../../tutorial/setup_fcm.py
   :start-after: # Start 4
   :end-before: # End 4

Subsequently we employ the `least-square-fit function from NumPy <https://docs.
scipy.org/doc/numpy-1.13.0/reference/generated/numpy.linalg.lstsq.html>`_ to
fit the symmetry reduced (irreducible) set of parameters.

.. literalinclude:: ../../../../tutorial/setup_fcm.py
   :start-after: # Start 5
   :end-before: # End 5
