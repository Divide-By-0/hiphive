.. _tutorial_fit_methods:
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
train the parameters of a :term:`force constant potential`. As in the previous
section of the tutorial we will consider aluminum. This time, however, we will
be more ambitious and inspect more carefully the accuracy of the :term:`force
constant potential` (FCP).

We start with the preparation of the reference data

.. container:: toggle

    .. container:: header

        *Code for preparing reference data*

    .. literalinclude:: ../../../../tutorial/3_fit_methods.py
       :end-before: # End prepare_data

Setting up the FCP and preparing the training process proceeds in analoguous
fashion to the first section of the tutorial. This time, however, we will
employ a larger training set as well as larger cells. As a result the
preparation of the fit matrices takes more time, whence we attempt to reload
them from file if available.

.. container:: toggle

    .. container:: header

        *Code for setting up training process*

    .. literalinclude:: ../../../../tutorial/3_fit_methods.py
       :start-after: # Start setup
       :end-before: # End setup


Optimization using least squares
--------------------------------

Having executed the first parts we are now in a position to train the FCP. As
discussed in the :ref:`first section of this tutorial <linear_problem>` finding
an optimal set of parameters :math:`\boldsymbol{a}` is equivalent to finding a
solution to the linear problem

.. math::

   \boldsymbol{f} = \boldsymbol{M} \boldsymbol{a},

where :math:`\boldsymbol{a}` is the vector of irreducible
parameters, :math:`\boldsymbol{f}` is a vector obtained by vertically stacking
the vectors of all target force components, and :math:`\boldsymbol{M}` is the
"super" fit matrix obtained by vertically stacking the fit (sampling) matrices
of all :math:`n_s` structures included in the training set.

First we consider a standard least square optimization approach, i.e. we seek
to solve

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   ||\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}||_2
   \right\},

where we require :math:`3Nn_s > n_p`, i.e. the number of rows in
:math:`\boldsymbol{M}` must be larger than the number of parameters, or in
other words the problem must be *overdetermined*.

To achieve this in practice we can resort to the :func:`linalg.lstsq`
function in `NumPy
<https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.linalg.lstsq.html>`_.
After the fit has completed we need to copy the optimal set of parameters back
into the fit job, after which we can obtain an overview of the parameter values
for each orbit.

.. literalinclude:: ../../../../tutorial/3_fit_methods.py
   :start-after: # Start least_squares
   :end-before: # End least_squares

Note that :func:`linalg.lstsq` returns a data tuple, the first item of which
are the final parameters. The other data is discarded here.

An inspection of the parameters immediately reveals that, as expected, the
interactions decay very quickly with distance (i.e., the size of the cluster).

In general having to solve an overdetermined problem is not desirable as it
requires more data. While this appears to be of little concern in the case of
high symmetry strutures (such as FCC Al) and FCP with a relatively low order
(such as second and third-order terms within a short cutoff range), it quickly
becomes important when dealing with larger systems, systems of lower symmetry
and/or higher expansion orders.

Furthermore, one should consider that the rows of the fit matrix for a given
structure are actually rather strongly correlated. More advanced optimization
techniques are therefore in order and will accordingly be considered in the
following.

:term:`LASSO`
-------------

The `least absolute shrinkage and selection operator (LASSO)
<https://en.wikipedia.org/wiki/Lasso_(statistics)>`_ is a method for performing
variable selection and regularization in problems in statistics and machine
learning. Here, we will employ it in the context of :term:`compressive sensing`
to find physically sound solutions to *underdetermined* problems [NelHarZho13]_
[ZhoNieXia14]_. Specifically, we will find solutions to the following problem

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   ||\boldsymbol{a}||_1 | ||\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}||_2 < \varepsilon
   \right\}.

That is we will identify parameter vectors :math:`\boldsymbol{a}`, for which the
:math:`\ell_1`-norm is as small as possible while still solving the original
linear equation within a certain target precision :math:`\varepsilon`. Now we
require :math:`3Nn_s \ll n_p` and thus a (markedly) underdetermined system.

To demonstrate this approach in the present example, we will artificially
truncate the :math:`\boldsymbol{M}` matrix and employ the `LASSO implementation from
scitkit-learn
<http://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html>`_.

.. literalinclude:: ../../../../tutorial/3_fit_methods.py
   :start-after: # Start lasso
   :end-before: # End lasso

Inspection of the final parameters shows that this approach yields values that
are close to the results from the least-squares fit. Yet only 200 rows of
:math:`\boldsymbol{M}` were employed compared to 3240 in the case of the least-squares
fit. It is furthermore apparent that as expected LASSO yields *sparse*
solutions as many parameters are exactly zero. While the least-squares
optimization yields 89 parameters with an absolute value over 0.001, in the
case of LASSO one obtains merely 31.


Bayesian ridge regression
-------------------------

The above excercise can be readily repeated using `Bayesian ridge regression
<http://scikit-learn.org/stable/auto_examples/linear_model/plot_bayesian_ridge.html>`_
as implemented in `scikit-learn
<http://scikit-learn.org/stable/modules/generated/sklearn.linear_model.BayesianRidge.html>`_.

.. literalinclude:: ../../../../tutorial/3_fit_methods.py
   :start-after: # Start brr
   :end-before: # End brr

While explicit interface functions are available in :program:`HiPhive` for
Bayesian ridge regression and LASSO, various other algorithms are available in
`scipy <https://www.scipy.org/>`_, `scitkit-learn <http://scikit-learn.org/>`_,
or `TensorFlow <https://www.tensorflow.org/>`_ and can be combined with
:program:`HiPhive` with little effort.


Source code
-----------

The complete source code is available in `tutorial/3_fit_methods.py`.

.. container:: toggle

    .. container:: header

       ..

    .. literalinclude:: ../../../../tutorial/3_fit_methods.py
