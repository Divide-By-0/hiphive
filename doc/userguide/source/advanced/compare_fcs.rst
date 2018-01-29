.. _advanced_compare_fcs:
.. highlight:: python
.. index::
   single: Advanced topics; Compare force constants

Compare force constants
=======================
This tutorial compares second and third order force constants computed with hiphive and phono3py.


First run

``python prepare_training_structures.py``


then you can compute phono3py force constants via

``python compute_phono3py_fcs.py``

and compute force constants with hiphive

``python setup_containers.py``

``python compute_hiphive_fcs.py``

and finally in order to compare the force constants run 

``python compare_fcs.py``

The comparison yields something like

+---------+---------------+---------------+
|         | FC2 error (%) | FC3 error (%) |
+---------+---------------+---------------+
| Model 2 |    1.1439     |               |
+---------+---------------+---------------+
| Model 3 |    0.9698     |    2.3236     |
+---------+---------------+---------------+
| Model 4 |    0.1359     |    1.1554     |
+---------+---------------+---------------+




