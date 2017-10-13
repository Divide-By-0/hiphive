.. _tutorial_fcp_advanced:
.. highlight:: python
.. index::
   single: Tutorial; Advanced FCP construction

.. _linear_problem:

Advanced FCP construction
=========================

This tutorial provides a more detailed view of the training process and
illustrates how to use different optimization techniques to train the
parameters of a :term:`force constant potential`.

The first part of the script is very similar to the previous examples.

.. container:: toggle

    .. container:: header

       Code for preparations and setup

    .. literalinclude:: ../../../../tutorial/fcp_advanced.py
       :end-before: # End preparations

We continue by creating a :class:`ForceConstantPotential
<hiphive.ForceConstantPotential>` object for Al including second-order terms up
to 6.0 Å that is subsequently used to initialize a :class:`HiPhive
<hiphive.HiPhive>` object. We then add the first training structure (single
displacement, "`phonopy` style") from the input database and, as in the
previous examples, call the :func:`update_fit_data
<hiphive.HiPhive.update_fit_data>` function to set up the training process.
While in the previous sections we used the :func:`train
<hiphive.HiPhive.train>` function to obtain optimized FCP parameters, this time
we rather call the :func:`get_fit_data <hiphive.HiPhive.get_fit_data>` method
to explicitly retrieve both the fit matrix (`M`) and the corresponding vector
of target forces (`f`).

.. literalinclude:: ../../../../tutorial/fcp_advanced.py
   :start-after: # Start training
   :end-before: # End training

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
optimization algorithms can be accessed by directly interfacing with `scitkit-
learn <http://scikit-learn.org/>`_ or `TensorFlow
<https://www.tensorflow.org/>`_. For convenience several common methods from
scikit-learn have been made accessible via simplified interfaces, including
Bayesian ridge regression (:func:`fit_bayesian_ridge
<fit_methods.fit_bayesian_ridge>`), :term:`LASSO` (:func:`fit_lasso
<fit_methods.fit_lasso>`), and automatic relevance determination regression
(ARDR; :func:`fit_ardr <fit_methods.fit_ardr>`).

To analyze the thus obtained parameters, we need to write the parameters back
to the :class:`HiPhive <hiphive.HiPhive>` object using the
:func:`set_irreducible_parameters <hiphive.HiPhive.set_irreducible_parameters>`
function. Afterwards we can for example print information concerning the orbits
along with their associated parameters to stdout or carry out other analysis
tasks.

Using the approach described above one can also interface :program:`HiPhive`
with optimization techniques available via external libraries. As indicated
above, simplified interfaces to several such methods are already included in
:program:`HiPhive` and will be illustrated in the :ref:`following section
<tutorial_fit_methods>`.


Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in `tutorial/fcp_advanced.py`.

    .. literalinclude:: ../../../../tutorial/fcp_advanced.py
