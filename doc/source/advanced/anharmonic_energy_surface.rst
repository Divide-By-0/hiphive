.. _advanced_anharmonic_pes:
.. highlight:: python
.. index::
   single: Advanced topics; Anharmonic potential energy surface


Anharmonic potential energy surface
===================================

In this tutorial we study the potential energy surface (PES) for a (110) Cu
slab. The atoms at the surface experience a strong anharmonic PES due to the
asymmetry in bonds normal to the surface. We test how well 2nd and 3rd order
models can describe this PES by examining their capacity to predict the energy
landscape when shifting the entire top surface layer up and down.

.. figure:: _static/energy_surface.svg

    Energy surface obtained from the full model (EMT) as well as a 2nd and
    2nd+3rd order force constant potential.

By carrying out ensemble fitting (`bagging <http://scikit-learn.org/stable/modules/ensemble.html>`_)
we obtain a distribution of force constant models. Using these models we can
estimate how sensitive our model is with respect to a complex property such as
the PES.

.. figure:: _static/ensemble_energy_surface.svg

    Several 2nd+3rd models compared with the ensemble average (bold black
    line, same as 2nd+3rd in figure above).

This also illustrates the advantage of ensemble fitting and using averaged
parameters. The average model is much more stable and less prone to
`overfitting <(https://en.wikipedia.org/wiki/Bootstrap_aggregating)>`_.

It is important to remember though to feed the model with good data, i.e. if
we want to sample the PES with displacements up to 0.5 A we should not train
the model with configurations rattled with 0.01 A.


Source code
-----------

.. |br| raw:: html

   <br />

.. container:: toggle

    .. container:: header

       Prepare data |br|
       ``tutorial/advanced/anharmonic_energy_surface/prepare_data.py``

    .. literalinclude:: ../../../tutorial/advanced/anharmonic_energy_surface/prepare_data.py

.. container:: toggle

    .. container:: header

       Setup structure continaer |br|
       ``tutorial/advanced/anharmonic_energy_surface/setup_containers.py``

    .. literalinclude:: ../../../tutorial/advanced/anharmonic_energy_surface/setup_containers.py

.. container:: toggle

    .. container:: header

       Energy surface |br|
       ``tutorial/advanced/anharmonic_energy_surface/energy_surface.py``

    .. literalinclude:: ../../../tutorial/advanced/anharmonic_energy_surface/energy_surface.py

.. container:: toggle

    .. container:: header

       Ensemble energy surface |br|
       ``tutorial/advanced/anharmonic_energy_surface/ensemble_energy_surface.py``

    .. literalinclude:: ../../../tutorial/advanced/anharmonic_energy_surface/ensemble_energy_surface.py

.. container:: toggle

    .. container:: header

       Utility functions |br|
       ``tutorial/advanced/anharmonic_energy_surface/tools.py``

    .. literalinclude:: ../../../tutorial/advanced/anharmonic_energy_surface/tools.py
