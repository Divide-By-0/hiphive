HiPhive
=======

**HiPhive** is a tool for efficiently extracting high order force constant
matrices from atomistic simulations, most commonly density functional
theory calculations. It has been implemented in the form of a Python library,
which allows it to be readily integrated with countless first-principles codes
and analysis tools accessible in Python. **HiPhive** features a simple and
intuitive user interface:
```
fcp = ForceConstantPotential(primitive_cell, cutoffs)
hp = HiPhive(fcp)
hp.add_structure(training_structure)
hp.update_fit_data()
hp.train()
```

Requirements
------------
**HiPhive** requires Python3 and invokes functionality from
several external libraries including the [atomic simulation environment
ASE](https://wiki.fysik.dtu.dk/ase) and
[spglib](https://atztogo.github.io/spglib/).

Installation
------------
**HiPhive** can be installed by running
```
python3 setup.py install --user
```
Please note that the dependency on scikit-learn is not enforced during
installation and must be handled manually.


Authors
-------
* Fredrik Eriksson
* Erik Fransson
* Paul Erhart
