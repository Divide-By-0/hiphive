:program:`HiPhive` — high order force constants for the masses
**************************************************************

:program:`HiPhive` is a tool for efficiently extracting high order force constant
matrices (FCMs) from atomistic simulations, most commonly density functional
theory calculations. It has been implemented in the form of a Python library,
which allows it to be readily integrated with countless first-principles codes
and analysis tools accessible in Python.

:program:`HiPhive`, which requires in Python3, invokes functionality from
several external libraries including the `atomic simulation
environment (ASE) <https://wiki.fysik.dtu.dk/ase>`_ and `spglib
<https://atztogo.github.io/spglib/>`_.  It can furthermore handle
select data files from `lammps <http://lammps.sandia.gov/>`_, `phonopy
<https://atztogo.github.io/phonopy/>`_/`phono3py
<https://atztogo.github.io/phono3py/>`_, and `shengbte
<http://www.shengbte.org/>`_.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   overview
   background
   installation
   tutorial/index
   examples/index
   algorithms
   moduleref/index

   bibliography
   glossary
   genindex
