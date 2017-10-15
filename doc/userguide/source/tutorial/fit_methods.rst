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

       Show source code for initialization and set up

    .. literalinclude:: ../../../../tutorial/fit_methods.py
       :end-before: # End setup


Methods to be compared
----------------------

In the following we will compare four different optimization methods

* `least-squares <http://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares>`_
  via :func:`fit_L2 <hiphive.fit_methods.fit_L2>`
* `LASSO <http://scikit-learn.org/stable/modules/linear_model.html#lasso>`_
  via :func:`fit_lasso <hiphive.fit_methods.fit_lasso>`
* `Bayesian ridge regression <http://scikit-learn.org/stable/modules/linear_model.html#bayesian-ridge-regression>`_
  via :func:`fit_bayesian_regression <hiphive.fit_methods.fit_bayesian_regression>`
* `Automatic relevance determination regression <http://scikit-learn.org/stable/modules/linear_model.html#automatic-relevance-determination-ard>`_
  via :func:`fit_ardr <hiphive.fit_methods.fit_ardr>`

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
"super" fit matrix obtained by vertically stacking the fit (sampling) matrices
of all :math:`n_s` structures included in the training set.

As discussed in the :ref:`previous section <linear_problem>`, least-squares
optimization means approaching this task as follows

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   ||\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}||_2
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
   ||\boldsymbol{a}||_1
   | ||\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}||_2 < \varepsilon
   \right\}.

That is we will identify parameter vectors :math:`\boldsymbol{a}`, for which
the :math:`\ell_1`-norm is as small as possible while still solving the
original linear equation within a certain target precision. Now we require
:math:`3Nn_s \ll n_p` and thus a (markedly) underdetermined system. In practice
the above equation is inconvenient to solve due to the inequality condition
whence one commonly adopts the following unconstrained approach

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   \alpha ||\boldsymbol{a}||_1
   + \frac{1}{2} ||\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}||^2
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

The results show that Bayesian ridge regression yields a very stable behavior,
which is closely follows the least-squares results *except* for the non-
monotonic behavior around :math:`n_t\approx n_p`.

The RMSE also decays monotonically in the case of LASSO albeit for
:math:`n_t<n_p` with a somewhat larger error. Here, the :math:`\alpha` value
has been optimized for each training set (see :func:`fit_lasso
<hiphive.fit_methods.fit_lasso>`). It is, however, noteworthy that while the
errors are larger the number of non-zero parameters is, systematically smaller.
This can be computationally advantageous if the force constant potential is to
be sampled for example by molecular dynamics simulations.

The ARDR approach, finally, clearly outperforms all other methods for
:math:`n_t\lesssim n_p`, reaching RMSE values below 25 meV/Å, although the
error bars, i.e. the scatter between different training sets is also larger.
For larger training sets, however, the error increases markedly and the results
from the algorithm become unreliable.

This comparison provides some clues as to which algorithm can be expected to
perform best in different limits. Bayesian ridge regression is very stable and,
quite importantly, yields a systematic improvement with training set size.
LASSO yields somewhat larger errors but can yield parameters that provide a
compromise between accuracy and computational efficiency. The ARDR method,
finally, appears to perform better than any other approach in the
underdetermined limit (at least for the present application).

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
