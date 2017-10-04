.. _tutorial_fcp_setup:
.. highlight:: python
.. index::
   single: Tutorial; Setting up a force constant potential

Setting up a FCP
================

This tutorial illustrates how to set up and train a :term:`force constant
potential` (FCP). To this end, we will employ both the
:class:`ForceConstantPotential <hiphive.ForceConstantPotential>` and the
:class:`FitJob <fit_job.FitJob>` classes.

Before we can start we need to import the :program:`hiPhive`
library along with some functions from `ASE <https://wiki.fysik.dtu.dk/ase>`_
as well as NumPy.

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :end-before: # End 0

In the first step we set up a FCP (:class:`ForceConstantPotential
<hiphive.ForceConstantPotential>`) for aluminum including second-order
force constant (FC) terms up to a cutoff radius of 5.2 Å (third nearest
neighbors) and third-order terms up to 3.0 Å (first nearest neighbors).

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :start-after: # Start 1a
   :end-before: # End 1a

In order to train the FCP we require reference data. In the present example we
simply use the `effective medium theory (EMT) calculator
<https://wiki.fysik.dtu.dk/ase/ase/calculators/emt.html>`_ contained in ASE.
Note that the following code block does not involve any calls to
:program:`hiPhive` methods. In practical situations the reference data would
usually be provided by :term:`DFT` calculations.

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :start-after: # Start 1b
   :end-before: # End 1b

Now we are in a position to fit the FCP. To this end, we first initialize a
:term:`fit job` (:class:`FitJob <fit_job.FitJob>`) using the reference data
generated previously.

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :start-after: # Start 1c
   :end-before: # End 1c

Then we resort to the least square optimization strategy fot fitting the
parameters of the FCP.

.. todo::
   Complete this part of the description once the high-level user interface has
   advanced a bit more.

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :start-after: # Start 1d
   :end-before: # End 1d

After the training has completed we can take a look at the force constant
parameters

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :start-after: # Start 1e
   :end-before: # End 1e
