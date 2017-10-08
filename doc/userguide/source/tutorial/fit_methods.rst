.. _tutorial_fit_methods:
.. highlight:: python
.. index::
   single: Tutorial; Training methods
   single: Tutorial; Optimization methods

Training methods
================

This tutorial illustrates how to use different optimization techniques to train
the parameters of a :term:`force constant potential`.

The first part of the script is very similar to the previous examples.

.. container:: toggle

    .. container:: header

       Show source code

    .. literalinclude:: ../../../../tutorial/fit_methods.py
       :end-before: # End preparations


Handling fit matrices
---------------------

We continue by setting a  :class:`ForceConstantPotential
<hiphive.ForceConstantPotential>` object for Al including second-order terms up
to 6.0 Å that is subsequently used to initialize a :class:`HiPhive
<hiphive.HiPhive>` object. We then add the first (`phonopy` style) training
structure from the input database and as in the previous examples call the
:func:`update_fit_data <hiphive.fitjob.update_fit_data>` function to set up the
training. While in the previous sections we now used the :func:`train
<hiphive.HiPhive.train>` function to obtain optimized FCP parameters, this time
we rather call the :func:`get_fit_data <hiphive.fitjob.get_fit_data>` method to
retrieve both the fit matrix (`M`) and the corresponding vector of target
forces (`f`).

.. _linear_problem:

The tasks carried out by the :func:`update_fit_data
<hiphive.fitjob.update_fit_data>` function are usually the computationally most
demanding ones and :ref:`should hence not be needlessly repeated
<tutorial_restart>`. In this step the :ref:`displacement vectors
<displacement_vector>` :math:`\boldsymbol{u}` of each input structure are
convoluted with the cluster basis to obtain a representation in the form of a
matrix, in which each row corresponds to one force component. More
specifically, each structure :math:`k` is represented by a matrix
:math:`\boldsymbol{M}^{(k)} \in \mathbb{R}^{3N\times n_p}` where :math:`N` is
the number of atoms and :math:`n_p` is the number of irreducible parameters,
i.e.

.. math::

   \boldsymbol{f}^{(k)} = \boldsymbol{M}^{(k)} \boldsymbol{a}

where :math:`\boldsymbol{f}^{(k)}` is the vector composed of the force
components for structure :math:`k` and :math:`\boldsymbol{a}` is the vector of
the irreducible parameters. Finding optimal parameters is thus equivalent to
solving a linear problem. The :func:`get_fit_data
<hiphive.HiPhive.get_fit_data>` function simply returns the fit matrices
:math:`\boldsymbol{M}^{(k)}` for all structures included in the fit job
vertically stacked on top of each other to obtain a "super" fit matrix
:math:`\boldsymbol{M}` as well as the associated "super" force vector
:math:`\boldsymbol{f}`.

.. todo::

   A schematic figure here would be ideal that shows the matrix vector
   multiplication by rectangles.

Once the (super) fit matrix :math:`\boldsymbol{M}` is available we can resort
to a number of different algorithms to optimize the FCP parameters. Here we
employ the least square minimization function from NumPy. Many other
optimization algorithms can be accessed by directly interfacing to `scitkit-
learn <http://scikit-learn.org/>`_ or `TensorFlow
<https://www.tensorflow.org/>`_. For convenience several common methods from
scikit-learn are accessible via simplified interfaces including Bayesian ridge
regression (:func:`fit_bayesian_ridge <fit_methods.fit_bayesian_ridge>`),
:term:`LASSO` (:func:`fit_lasso <fit_methods.fit_lasso>`), and automatic
relevance determination regression (ARDR; :func:`fit_ardr
<fit_methods.fit_ardr>`).

.. literalinclude:: ../../../../tutorial/fit_methods.py
   :start-after: # Start fit_fcp
   :end-before: # End fit_fcp

To analyze the thus obtained parameters, we need to write the parameters back
to the :class:`HiPhive <hiphive.HiPhive>` object using the
:func:`set_irreducible_parameters <hiphive.HiPhive.set_irreducible_parameters>`
function. Afterwards we can for example print information concerning the orbits
along with their associated parameters to stdout or carry out other analysis
tasks.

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

.. literalinclude:: ../../../../tutorial/fit_methods.py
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

LASSO
-----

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
-------------------------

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

The complete source code is available in `tutorial/fit_methods.py`.

.. container:: toggle

    .. container:: header

       ..

    .. literalinclude:: ../../../../tutorial/fit_methods.py
