.. index:: Installation

Installation
************


Setup
=====

In the most simple case, :program:`HiPhive` can be installed by simply
running::

    python3 setup.py install --user

in the root directory. This will set up :program:`HiPhive` as a Python module
for the current user. To ensure that the installation has succeeded it is
recommended to run the tests::

    cd tests
    python3 __init__.py


Requirements
============

:program:`HiPhive` requires Python3 and depends on the `numpy
<http://www.numpy.org/>`_, `spglib <https://atztogo.github.io/spglib/>`_, and
`ase <https://wiki.fysik.dtu.dk/ase>`_ packages. If you want to use more
advanced optimization techniques
(`LASSO <http://scikit-learn.org/stable/modules/linear_model.html#lasso>`_,
`Bayesian ridge regression <http://scikit-learn.org/stable/modules/linear_model.html#bayesian-ridge-regression>`_,
`automatic relevance determination regression  <http://scikit-learn.org/stable/modules/linear_model.html#automatic-relevance-determination-ard>`_ etc.) one
also requires `scitkit-learn <http://scikit-learn.org/>`_. To prepare reference
data for the tutorial `phonopy <https://atztogo.github.io/phonopy/>`_ must be
installed, which is also generally recommended for analysis of second-order
force constants.
