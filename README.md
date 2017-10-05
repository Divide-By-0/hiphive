hiPhive
=======

``hiPhive`` is a tool for efficiently extracting high order force constant
matrices from atomistic simulations, most commonly density functional
theory calculations. It has been implemented in the form of a Python library,
which allows it to be readily integrated with countless first-principles codes
and analysis tools accessible in Python.

``hiPhive``, which requires Python3, invokes functionality from
several external libraries including the `atomic simulation
environment` [ASE](https://wiki.fysik.dtu.dk/ase) and
[spglib](https://atztogo.github.io/spglib/).

Authors
-------
* Fredrik Eriksson
* Erik Fransson
* Paul Erhart


Tests
-----
Run tests via `python3 tests/__init__.py`