HiPhive
=======

**HiPhive** is a tool for efficiently extracting high order force constant
matrices from atomistic simulations, most commonly density functional
theory calculations. It has been implemented in the form of a Python library,
which allows it to be readily integrated with countless first-principles codes
and analysis tools accessible in Python. **HiPhive** features a simple and
intuitive user interface:
```
# initialize
fcp = ForceConstantPotential(primitive_cell, cutoffs)
# load training structures
hp = HiPhive(fcp, training_structures)
# obtain force constants
hp.update_fit_data()
hp.train()
```

Requirements
------------
**HiPhive** requires Python3 and invokes functionality from
several external libraries including the [atomic simulation environment
ASE](https://wiki.fysik.dtu.dk/ase) and
[spglib](https://atztogo.github.io/spglib/).


Authors
-------
* Fredrik Eriksson
* Erik Fransson
* Paul Erhart
