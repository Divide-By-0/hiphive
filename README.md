HiPhive
=======

[![Build status](https://gitlab.com/materials-modeling/hiphive/badges/master/build.svg)](https://gitlab.com/materials-modeling/hiphive/commits/master)
[![Overall test coverage](https://gitlab.com/materials-modeling/hiphive/badges/master/coverage.svg)](https://materials-modeling.gitlab.io/hiphive/.test/coverage)

**HiPhive** is a tool for efficiently extracting high order force constants
from atomistic simulations, most commonly density functional theory
calculations. A detailed description of the functionality provided as well as an
extensive tutorial can be found in the
[user guide](https://hiphive.gitlab.io/hiphive/.test/userguide/).

**HiPhive** is written in Python, which allows
easy integration with countless first-principles codes and analysis tools
accessible in Python, and allows for a simple and intuitive user interface:. For
example using the following snippet one can train a force constant potential
```
cs = ClusterSpace(primitive_cell, cutoffs)
sc = StructureContainer(cs, list_of_training_structure)
opt = Optimizer(sc.get_fit_data())
opt.train()
fcp = ForceConstantPotential(cs, opt.parameters)
```
after wich it can be analyzed in various ways, e.g., to generate phonon
dispersions, to compute phonon lifetimes, or to run molecular dynamics
simulations.


Installation
------------
To install **HiPhive** run
```
python3 setup.py install --user
```
Note that **HiPhive** requires Python3 and invokes functionality from
several external libraries including the
[atomic simulation environment](https://wiki.fysik.dtu.dk/ase),
[spglib](https://atztogo.github.io/spglib/) and
[SymPy](http://www.sympy.org/en/index.html)
Please note that the dependency on
[scikit-learn](http://scikit-learn.org/)
is not enforced during installation via pip.
Please consult the
[user guide](https://materials-modeling.gitlab.io/hiphive/.test/userguide/installation.html)
for details.


Authors
-------
* Fredrik Eriksson
* Erik Fransson
* Paul Erhart

**HiPhive** has been developed at Chalmers University of Technology in
Gothenburg, Sweden in the
[Materials and Surface Theory division](http://www.materialsmodeling.com)
at the Department of Physics.
