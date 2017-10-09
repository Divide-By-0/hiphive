.. index:: Installation

Installation
************

Requirements
============

:program:`HiPhive` requires Python3 and depends on the following packages

* `numpy <http://www.numpy.org/>`_
* `spglib <https://atztogo.github.io/spglib/>`_
* `ase <https://wiki.fysik.dtu.dk/ase>`_

If you want to use more advanced optimization techniques (LASSO, Bayesian ridge
regression etc.) one also requires

* `scitkit-learn <http://scikit-learn.org/>`_

To prepare reference data for the tutorial one requires

* `phonopy <https://atztogo.github.io/phonopy/>`_

which is also generally recommended for analysis of second-order force
constants.


Setup
=====

At the moment :program:`HiPhive` still has to be set up manually but the effort
is minimal. Provided the above mentioned dependencies are satisfied, all that
is required is to ensure that the :program:`HiPhive` root directory is the
Python path. Assuming you are located in the root directory you can simply
execute::

    export PYTHONPATH=$PWD:$PYTHONPATH

To avoid repeating this step you can add the following line to `.bashrc` (or
the equivalent configuration script of the shell you are using)::

    export PYTHONPATH=<path_to_hiphive>:$PYTHONPATH

where `<path_to_hiphive>` should be replaced with the absolute path to the
:program:`HiPhive` directory.

To ensure that everything is working as advertised it is strongly recommended
to run the tests. To this end, change into the `<path_to_hiphive>/tests`
subdirectory and execute::

    python3 __init__.py

