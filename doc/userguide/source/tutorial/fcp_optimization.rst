.. _tutorial_fcp_optimization:
.. highlight:: python
.. index::
   single: Tutorial; Optimization methods
   single: Tutorial; Fitting a force constant potential
   single: Tutorial; Training a force constant potential

.. todo::
    data and figures that illustrate the performance of the different
    algorithms; a few words on LASSO and KKR?; write and read restart files

Optimization methods
====================

This tutorial will illustrate how to use different optimization techniques to
train the parameters of a :term:`force constant potential` and how to interface
with external optmization methods from e.g., `scitkit-learn <http://scikit-
learn.org/>`_ or `TensorFlow <https://www.tensorflow.org/>`_. This tutorial
continues from the :ref:`previous section <tutorial_fcp_setup>`, in which we
have set up a FCP for aluminum.

:term:`LASSO`

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :start-after: # Start 2a
   :end-before: # End 2a

:term:`Kernel ridge regression`

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :start-after: # Start 2b
   :end-before: # End 2b

Interfacing directly with sciki-learn

.. literalinclude:: ../../../../tutorial/fcp_construction.py
   :start-after: # Start 2c
   :end-before: # End 2c
