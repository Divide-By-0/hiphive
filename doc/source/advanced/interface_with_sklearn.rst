.. _advanced_interface_sklearn:
.. highlight:: python
.. index::
   single: Advanced topics; Interface with sk-learn


Interface with sk-learn
=========================
In this tutorial we showcase how you can easily interface the hiphive workflow
with python packages, like scikit-learn.


Regression
----------
While hiphive provides an inteface to many of the sklearn linear models, not all
are included. As a user you can easily extend our interface by for example
adding a new linear model, or submit a feature request via gitlab. Our goal is
however not to include all possible functionalities that exists in sk-learn but
rather provide a clean interface for the most commonly used functions. You can
easily use sk-learn directly via code snippts like

.. code-block:: python

    from sklearn.linear_model import HuberRegressor
    A, y = sc.get_fit_data()
    hr = HuberRegressor()
    hr.fit(A, y)
    fcp = ForceConstantPotential(cs, hr.coef_)


where the HuberRegressor (not included in our fitting module) is used for
finding the optimal parameters.

t-SNE
-----
Besides regression you can easily interface with other functionality aswell. In
this section we try out the t-distributed Stochastic Neighbor Embedding (t-SNE)
algorithm for visualizing datasets.

This is done for Ti which has three stable phases HCP, BCC and the omega
structure.

It is not clear how useful this particular algorithm is for analyzing fit
matrices but the point is rather to show how easily these types of algorithms
can be used together with hiphive.


.. figure:: _static/Ti_tsne_analysis.svg

    t-SNE analysis of a Ti dataset consisting of BCC, HCP and omega structures
    aswell as configuration sampled at high temperature MD.


Other
-----
While this tutorial focused on how to interface with scikit-learn functionality
there is no problem with interfacing with any other code.     
Noteworthy mentions are

* `SciPy <https://www.scipy.org/>`_
* `TensorFlow <https://www.tensorflow.org/>`_
* ...