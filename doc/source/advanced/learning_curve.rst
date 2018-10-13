.. _advanced_learning_curve:
.. highlight:: python
.. index::
   single: Advanced topics; Learning curve

Learning curve
==============

This tutorial demonstrates the convergence behavior of three common optimization
algorithms with respect to training set size. Specifically, it considers
standard `least-squares regression <https://en.wikipedia.org/wiki/Least_squares>`_, 
`LASSO <http://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html>`_ and `automated relevance detection regression (ARDR) <http://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ARDRegression.html>`_.

Following the definition of basic parameters and the generation of a three 
reference structures, a fourth-order model for EMT Ni is prepared. Subsequently,
the `CrossValidationEstimator <fitting.CrossValidationEstimator>`_ is used to
obtain the evoluation of the cross validation (CV) score as a function of
training set size and the results are plotted.

We note that the performance of the Lasso and ARDR can differ a bit depending
on the hyperparameters, specially in the underdetermined regime.

Note that the CV score is an estimate of the predictive power of a model and
there is in inherent variance to this score due to the variance when
constructing the rattled structures, i.e. had three other structures been
chosen as training structures the learning curves would've looked slightly
different.

.. warning::

  Please note that calling functions that rely on the generation of pseudo-
  random numbers *repeatedly with the same seed* (i.e., repeatedly falling back
  to the default value) is **strongly** discouraged as it will lead to
  correlation. To circumvent this problem one can for example seed a sequence
  of random numbers and then use these numbers in turn as seeds.

.. figure::
    _static/learning_curves.svg


Source code
-----------

.. |br| raw:: html

   <br />

.. container:: toggle

    .. container:: header

       Structure container built in |br|
       ``tutorial/advanced/learning_curve/setup_structure_container.py``

    .. literalinclude:: ../../../tutorial/advanced/learning_curve/setup_structure_container.py

.. container:: toggle

    .. container:: header

       The learning curves are constructed and plotted in |br|
       ``tutorial/advanced/learning_curve/construct_learning_curves.py``

    .. literalinclude:: ../../../tutorial/advanced/learning_curve/construct_learning_curves.py
