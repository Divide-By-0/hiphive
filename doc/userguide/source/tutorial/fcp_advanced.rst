.. _tutorial_fcp_advanced:
.. highlight:: python
.. index::
   single: Tutorial; Advanced FCP construction

Advanced FCP construction
=========================

Getting started
---------------

This tutorial provides a more detailed view of the training process and
illustrates how to use different optimization techniques to train the
parameters of a :term:`force constant potential`.

.. literalinclude:: ../../../../tutorial/fcp_advanced.py
   :end-before: # End preparations

Following the usual initialization, we start by creating a
:class:`ForceConstantPotential <hiphive.ForceConstantPotential>` object for Al
including second-order terms up to 6.0 Å as well as third and fourth-order
terms up 4.1 Å. The FCP object is subsequently used to initialize a
:class:`HiPhive <hiphive.HiPhive>` object. We then add the first rattled
training structure from the input database.

.. literalinclude:: ../../../../tutorial/fcp_advanced.py
   :start-after: # Start basic training
   :end-before: # Separator basic training

First, we will use *all* the data to train a FCP. To this end, we call the
:func:`update_fit_data <hiphive.HiPhive.update_fit_data>` function to set up
the training process.

.. _fit_matrix:
.. _linear_problem:

The fit matrix
--------------

The tasks carried out by the :func:`update_fit_data
<hiphive.HiPhive.update_fit_data>` function are usually the computationally
most demanding ones and :ref:`should hence not be needlessly repeated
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
the irreducible parameters. Finding a set of optimal parameters is thus
equivalent to solving a linear problem.

The fit matrices :math:`\boldsymbol{M}^{(k)}` for all structures included in
the fit job can be retrieved using the :func:`get_fit_data
<hiphive.HiPhive.get_fit_data>` function. It returns the fit matrices for all
structures vertically stacked on top of each other to obtain a "super" fit
matrix :math:`\boldsymbol{M}` as well as the associated "super" force vector
:math:`\boldsymbol{f}`.

Least squares optimization
--------------------------

The most common approach to solving the linear problem described above is to
use the least-squares optimization approach, i.e. one solves

.. math::

   \boldsymbol{a}_\text{opt}
   = \arg\!\min_{\boldsymbol{a}} \left\{
   ||\boldsymbol{M} \boldsymbol{a} - \boldsymbol{f}||_2
   \right\},

which is the default behavior for the :func:`train <hiphive.HiPhive.train>`
function.

If one requires a finer level of control, one can retrieve the :math:`M` fit
matrix via the :func:`get_fit_data <hiphive.HiPhive.get_fit_data>` function and
use optimization methods provided by external libraries such as `scipy
<https://www.scipy.org/>`_, `scitkit-learn <http://scikit-learn.org/>`_, or
`TensorFlow <https://www.tensorflow.org/>`_. For convenience several common
methods from `scitkit-learn <http://scikit-learn.org/>`_ have been made
accessible via simplified interfaces, including Bayesian ridge regression
(:func:`fit_bayesian_ridge <fit_methods.fit_bayesian_ridge>`), :term:`LASSO`
(:func:`fit_lasso <fit_methods.fit_lasso>`), and automatic relevance
determination regression (ARDR; :func:`fit_ardr <fit_methods.fit_ardr>`).
Here, we employ the :func:`fit_least_squares
<fit_methods.fit_least_squares>` function to carry out a least-squares
optimization one can employ

.. literalinclude:: ../../../../tutorial/fcp_advanced.py
   :start-after: # Separator basic training
   :end-before: # End basic training

Here, we first carry out the training via :func:`fit_least_squares
<fit_methods.fit_least_squares>`. Afterwards, the optimal set of
parameters has to be copied back in the fit job via
:func:`set_irreducible_parameters
<hiphive.HiPhive.set_irreducible_parameters>`.

Convergence study
-----------------

So far nothing has been gained (except for a few extra lines of code) compared
to the previous example. Having explicit access to the :math:`\boldsymbol{M}`
matrix, however, provides much more control over the training process as will
be demonstrated now.

Instead of using all available for training at once, we will now consider the
convergence of the prediction error with the size of the training set. To this
end, we first add another rattled structure to the fit job, which will be used
for validation. A randomly chosen subset of :math:`n_t` rows from the fit
matrix of the first (training) structure will be employed to train the FCP,
which is subsequently used to predict the forces for the second (validation)
structure. The :math:`l_2`-norm of the difference between prediction and target
forces (equivalent to the root mean square error, RMSE) for the validation
structures serves as a measure for the level of convergence. This procedure is
repeated repeated ten times for a range of values for :math:`n_t`.

.. literalinclude:: ../../../../tutorial/fcp_advanced.py
   :start-after: # Start convergence study
   :end-before: # End convergence study

The error decreases monotonically with :math:`n_t`. The root mean square error
(RMSE) is large up to about 120, which is comparable to the number of
parameters in the fit (119) and thus coincides with the transition from an
underdetermined to an overdetermined problem. Ultimately in the present case
the RMSE converges to about 15 meV/A. This behavior is common for
least\-squares. In the next section of this tutorial it will be compared to
more advanced optimization strategies.

.. figure:: ../_static/fcp_advanced1.svg

  Convergence of root mean square error (RMSE) over the validation set as a
  function of training set size.

.. figure:: ../_static/fcp_advanced2.svg

  Predicted vs target forces for different training set sizes.

.. figure:: ../_static/fcp_advanced3.svg

  Difference between predicted and target forces for different training set
  sizes.


Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in `tutorial/fcp_advanced.py`

    .. literalinclude:: ../../../../tutorial/fcp_advanced.py
