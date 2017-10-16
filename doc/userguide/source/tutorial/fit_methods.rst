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
includes setting up a fourth order FCP for Al, initializing a fit job, and
adding training structures obtained using the `rattle` function.

.. container:: toggle

    .. container:: header

       Show source code for initialization and setup

    .. literalinclude:: ../../../../tutorial/fit_methods.py
       :end-before: # End setup


Methods to be compared
----------------------

In the following we will compare four different optimization methods

* `least-squares <http://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares>`_
  via :func:`fit_least_squares <fit_methods.fit_least_squares>`
* `LASSO <http://scikit-learn.org/stable/modules/linear_model.html#lasso>`_
  via :func:`fit_lasso <fit_methods.fit_lasso>`
* `Bayesian ridge regression <http://scikit-learn.org/stable/modules/linear_model.html#bayesian-ridge-regression>`_
  via :func:`fit_bayesian_ridge <fit_methods.fit_bayesian_ridge>`
* `Automatic relevance determination regression <http://scikit-learn.org/stable/modules/linear_model.html#automatic-relevance-determination-ard>`_
  via :func:`fit_ardr <fit_methods.fit_ardr>`

These methods will be applied to the task, which was already considered in the
preceding tutorial section, of training a fourth-order potential for FCC Al.
Specifically, we will compare the convergence behavior of these optimization
techniques with the number of rows in the fit matrix, i.e. the size of the
training set.

Notes on optimization
---------------------

As discussed in the :ref:`previous section of this tutorial <linear_problem>`
finding an optimal set of parameters :math:`\boldsymbol{a}` is equivalent to
solving the linear problem

.. math::

   \boldsymbol{f} = \boldsymbol{M} \boldsymbol{a},

where :math:`\boldsymbol{a}` is the vector of irreducible
parameters, :math:`\boldsymbol{f}` is a vector obtained by vertically stacking
the vectors of all target force components, and :math:`\boldsymbol{M}` is the
"super" fit matrix obtained by vertically stacking the fit matrices of all
:math:`n_s` structures included in the training set.

As discussed in the :ref:`previous section <linear_problem>`, least-squares
optimization means approaching this task as follows

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   \lVert\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}\Vert_2
   \right\},

While this approach is very stable if the problem is overdetermined
(:math:`3Nn_s > n_p`, where :math:`n_p` is the number of parameters), it can
yield unphysical and/or unreliable results in underdetermined situations. This
is for example illustrated by the non-monotonic decrease of the RMSE with
training set size observed in the previous section.

One of the objectives of the more advanced training techniques that will be
considered now, is therefore to provide more stable and reliable results, and
possibly a faster convergence with training set size.

LASSO
-----

It is worthwhile to consider in particular the `least absolute shrinkage and
selection operator (LASSO) <https://en.wikipedia.org/wiki/Lasso_(statistics)>`_
approach, which is a method for performing variable selection and
regularization in problems in statistics and machine learning. Here, we will
employ it in the context of :term:`compressive sensing` as it has been
suggested as particular efficient way to find physically sound solutions to
*underdetermined* problems [NelHarZho13]_ [ZhoNieXia14]_. The objective of the
LASSO method is to find solutions to the following problem

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   \lVert\boldsymbol{a}\rVert_1
   | \lVert\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}\rVert_2 < \varepsilon
   \right\}.

That is we will identify parameter vectors :math:`\boldsymbol{a}`, for which
the :math:`\ell_1`-norm is as small as possible while still solving the
original linear equation within a certain target precision specified by
:math:`\varepsilon`. Now we require :math:`3Nn_s \ll n_p` and thus a (markedly)
underdetermined system. In practice the above equation is inconvenient to solve
due to the inequality condition whence one commonly adopts the following
unconstrained approach

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   \alpha \lVert\boldsymbol{a}\rVert_1
   + \frac{1}{2} \lVert\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}\rVert^2
   \right\},

where the :math:`\alpha` parameter balances the accuracy of the fit versus the
sparseness of the solution.

Implementation
--------------

The general approach is very similar to the previous example, which is merely
extended to several different training techniques. In order to test the
performance of the different methods listed above, we construct the
:math:`\boldsymbol{M}^{(k)}` matrix for two structures. Then we randomly pick
:math:`n_t` rows from one of these :math:`\boldsymbol{M}^{(k)}` matrices, and
use *only* these data to train a FCP. The performance of this model is measured
(validated) by computing the root mean square error (RMSE) for the second
structure. This procedure is repeated for a range of :math:`n_t` values:

.. literalinclude:: ../../../../tutorial/fit_methods.py
   :start-after: # Start training
   :end-before: # End training


Results and conclusions
-----------------------

.. figure:: ../_static/fit_methods1.svg

  Convergence of root mean square error (RMSE) over the validation set as a
  function of training set size for different optimization techniques.

.. figure:: ../_static/fit_methods2.svg

  Number of parameters with an absolute value larger than :math:`10^{-5}` as a
  function of training set size for different optimization techniques.

The results show that Bayesian ridge regression yields a behavior similar to
least-squares although the notable reduction in the RMSE only occurs at larger
training sets.

In contrast to least-squares and Bayesian ridge regression, LASSO yields very
good RMSE values already in the strongly underdetermined limit reaching values
below 20 meV/A already for :math:`n_t\gtrsim 70 \approx 0.6 n_p`. Here, the
:math:`\alpha` value has been optimized for each training set (see
:func:`fit_lasso <fit_methods.fit_lasso>`). At least in the present
case, LASSO also yields the best RMSE in the overdetermined limit
(:math:`n_t>n_p`) reaching 12 meV/A for :math:`n_t=320`. Furthermore, the
sparseness of the LASSO solution is apparent from the number of non-zero
parameters being much smaller than for the other three methods, which
practically always yield full parameter vectors.

The ARDR approach, finally, yields a similar performance as LASSO for
:math:`n_t\ll n_p` but exhibits a hump for :math:`n_t\approx n_p`.

This comparison provides some clues as to which algorithm can be expected to
perform best in different limits. In the present case, LASSO and ARDR provide
the best performance. LASSO in particular yields very sparse solutions, which
benefits the computational efficiency, e.g., for molecular dynamics
simulations.

In either case, the present example demonstrates how for a given set of
training data, one can easily and efficiently compare different training
methods to obtain the best possible force constant potential given the
available data.

Source code
-----------

.. container:: toggle

    .. container:: header

        The complete source code is available in `tutorial/fit_methods.py`

    .. literalinclude:: ../../../../tutorial/fit_methods.py
