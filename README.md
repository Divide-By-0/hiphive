HiPhive
=======

[![Build status](https://gitlab.com/hiphive/hiphive/badges/master/build.svg)](https://gitlab.com/hiphive/hiphive/commits/master)
[![Overall test coverage](https://gitlab.com/hiphive/hiphive/badges/master/coverage.svg)](https://hiphive.gitlab.io/hiphive/.test/coverage)

**HiPhive** is a tool for efficiently extracting high order force constants
from atomistic simulations, most commonly density functional theory
calculations. A detailed description of the functionality provided as well as an
extensive tutorial can be found in the
[user guide](https://hiphive.gitlab.io/hiphive/.test/userguide/).

**HiPhive** is written in Python, which allows
easy integration with countless first-principles codes and analysis tools
accessible in Python, and allows for a simple and intuitive user interface:
```
fcp = ForceConstantPotential(primitive_cell, cutoffs)
hp = HiPhive(fcp)
hp.add_structure(training_structure)
hp.update_fit_data()
hp.train()
```

Installation
------------
To install **HiPhive** run
```
python3 setup.py install --user
```
Note that **HiPhive** requires Python3 and invokes functionality from
several external libraries including the
[atomic simulation environment](https://wiki.fysik.dtu.dk/ase) and
[spglib](https://atztogo.github.io/spglib/).
Please note that the dependency on
[scikit-learn](http://scikit-learn.org/)
is not enforced during installation via pip.
Please consult the
[user guide](https://hiphive.gitlab.io/hiphive/.test/userguide/installation.html)
for details.


Authors
-------
* Fredrik Eriksson
* Erik Fransson
* Paul Erhart

**HiPhive** has been developed at Chalmers University of Technology in
Gothenburg, Sweden in the
[Materials and Surface Theory division](http://www.materialsmodeling.com).
