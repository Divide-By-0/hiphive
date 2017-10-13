.. _tutorial_fit_methods:
.. highlight:: python
.. index::
   single: Tutorial; Training methods
   single: Tutorial; Optimization methods

Training methods
================

In this tutorial we will compare different optimization techniques to train
the parameters of a :term:`force constant potential`.

The first part of the script is very similar to the previous examples and
includes setting up a fourth order FCP for Al, initializing a fit job, adding a
training structure obtained using the `rattle` function, and loading a
reference second-order force constant matrix obtained via `phonopy`.

.. container:: toggle

    .. container:: header

       Show source code

    .. literalinclude:: ../../../../tutorial/fit_methods.py
       :end-before: # End setup


Methods to be compared
----------------------

In the following we will use four different optimization methods

* `least-squares <http://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares>`_ via :func:`fit_L2 <hiphive.fit_methods.fit_L2>`
* `LASSO <http://scikit-learn.org/stable/modules/linear_model.html#lasso>`_ via :func:`fit_lasso <hiphive.fit_methods.fit_lasso>`
* `Bayesian ridge regression <http://scikit-learn.org/stable/modules/linear_model.html#bayesian-ridge-regression>`_ via :func:`fit_bayesian_regression <hiphive.fit_methods.fit_bayesian_regression>`
* `Automatic relevance determination regression <http://scikit-learn.org/stable/modules/linear_model.html#automatic-relevance-determination-ard>`_ via :func:`fit_ardr <hiphive.fit_methods.fit_ardr>`


Performance comparison
----------------------

As discussed in the :ref:`first section of this tutorial <linear_problem>`
finding an optimal set of parameters :math:`\boldsymbol{a}` is equivalent to
finding a solution to the linear problem

.. math::

   \boldsymbol{f} = \boldsymbol{M} \boldsymbol{a},

where :math:`\boldsymbol{a}` is the vector of irreducible
parameters, :math:`\boldsymbol{f}` is a vector obtained by vertically stacking
the vectors of all target force components, and :math:`\boldsymbol{M}` is the
"super" fit matrix obtained by vertically stacking the fit (sampling) matrices
of all :math:`n_s` structures included in the training set.

In order to test the performance of the different methods listed above, we
construct the :math:`\boldsymbol{M}^{(k)}` matrix for two structures. Then we
randomly pick :math:`n_t` rows from one of these :math:`\boldsymbol{M}^{(k)}`
matrices, and use *only* these data to train a FCP. The performance of this
model is measured (validated) by computing the root mean square error (RMSE)
for the second structure. This procedure is repeated for a range of :math:`n_t`
values. These tasks are performed by the following code:

.. literalinclude:: ../../../../tutorial/fit_methods.py
   :start-after: # Start training
   :end-before: # End training

The RMSE plotted as a function of :math:`n_t` provides a useful visual
comparison of the performance of the different training protocols.

Todo
----

* generate figure (with script) to illustrate the performance of the different
  methods

Source code
-----------

.. container:: toggle

    .. container:: header

        The complete source code is available in `tutorial/fit_methods.py`.

    .. literalinclude:: ../../../../tutorial/fit_methods.py
