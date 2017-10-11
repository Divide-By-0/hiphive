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

Methods to be used
------------------

In the following we will use four different optimization methods

* least-squares via :func:`fit_L2 <hiphive.fit_methods.fit_L2>`
* :term:`LASSO` via :func:`fit_lasso <hiphive.fit_methods.fit_lasso>`
* :term:`Bayesian ridge regression` via :func:`fit_bayesian_regression <hiphive.fit_methods.fit_bayesian_regression>`
* :term:`Automatic relevance determination regression` via :func:`fit_ardr <hiphive.fit_methods.fit_ardr>`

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

## Least squares

If employ a standard least square optimization approach, we seek to solve

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   ||\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}||_2
   \right\},

where we commonly require :math:`3Nn_s > n_p`, i.e. the number of rows in
:math:`\boldsymbol{M}` should be larger than the number of parameters, or in
other words the problem must be *overdetermined*.

To carry out a least-squares optimization :program:`HiPhive` resorts to the
:func:`linalg.lstsq` function in `NumPy
<https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.linalg.lstsq.html>`_


Underdetermined systems and sparse solutions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In general, having to solve an overdetermined problem is not desirable as it
requires more data. While this appears to be of little concern in the case of
high symmetry structures (such as FCC Al) and FCP with a relatively low order
(such as second and third-order terms within a short cutoff range), it becomes
more important when dealing with larger systems, systems of lower symmetry
and/or higher expansion orders.

Furthermore, one should consider that the rows of the fit matrix for a given
structure are actually rather strongly correlated. More advanced optimization
techniques such as the ones considered below can therefore be advantageous.


LASSO
^^^^^

The `least absolute shrinkage and selection operator (LASSO)
<https://en.wikipedia.org/wiki/Lasso_(statistics)>`_ is a method for performing
variable selection and regularization in problems in statistics and machine
learning. Here, we will employ it in the context of :term:`compressive sensing`
to find physically sound solutions to *underdetermined* problems [NelHarZho13]_
[ZhoNieXia14]_. The objective of the LASSO method is to find solutions to the
following problem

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
whence one commonly adopts the followin unconstrained approach

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   \alpha ||\boldsymbol{a}||_1
   + \frac{1}{2} ||\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}||^2
   \right\},

where the :math:`\alpha` parameter balances the accuracy of the fit versus the
sparseness of the solution.

To demonstrate this approach in the present example, we will artificially
truncate the :math:`\boldsymbol{M}` matrix and employ the `LASSO implementation
from scitkit-learn
<http://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html>`_.

.. literalinclude:: ../../../../tutorial/fit_methods.py
   :start-after: # Start lasso
   :end-before: # End lasso

Inspection of the final parameters shows that this approach yields values that
are close to the results from the least-squares fit. Yet only 200 rows of
:math:`\boldsymbol{M}` were employed compared to 3240 in the case of the
least-squares fit. It is furthermore apparent that as expected LASSO yields
*sparse* solutions as many parameters are exactly zero. While the least-squares
optimization yields 89 parameters with an absolute value over 0.001, in the
case of LASSO one obtains merely 31.


Bayesian ridge regression
^^^^^^^^^^^^^^^^^^^^^^^^^

The above excercise can be readily repeated using `Bayesian ridge regression
<http://scikit-learn.org/stable/auto_examples/linear_model/plot_bayesian_ridge.html>`_
as implemented in `scikit-learn
<http://scikit-learn.org/stable/modules/generated/sklearn.linear_model.BayesianRidge.html>`_.

.. literalinclude:: ../../../../tutorial/fit_methods.py
   :start-after: # Start brr
   :end-before: # End brr

While explicit interface functions are available in :program:`HiPhive` for
e.g., Bayesian ridge regression and LASSO, various other algorithms are
available in `scipy <https://www.scipy.org/>`_, `scitkit-learn <http://scikit-
learn.org/>`_, or `TensorFlow <https://www.tensorflow.org/>`_ and can be
combined with :program:`HiPhive` with little effort.


Source code
-----------

.. container:: toggle

    .. container:: header

        The complete source code is available in `tutorial/fit_methods.py`.

    .. literalinclude:: ../../../../tutorial/fit_methods.py
