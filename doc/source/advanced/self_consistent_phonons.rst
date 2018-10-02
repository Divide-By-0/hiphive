.. _self_consistent_phonons:
.. highlight:: python
.. index::
   single: Advanced topics; Self consistent phonons


Self consistent phonons
=======================

In this section the basic self consistent phonons module in hiphive will be
highlighted. We use the same example as in the effective harmonic models
tutorial (link here) i.e. Nickel FCC with an EMT calculator as reference
potential.

The basic algorithm for self consistent phonons in hiphive resembles, to the
best of our knowledge, very closesly the algorithm laid out by Ion Errea,
Matteo Calandra and Francesco Mauri [cite and check].

First an harmonic model :math:`\Phi(\mathbf{x}_0)` is generated from the initial parameter vector :math:`\mathbf{x}_0` obtained from fitting with structures with small random displacements.

This initial harmonic model, :math:`\Phi(\mathbf{x}_0)`, can be used to generate phonon rattled structures at
the desired temperature. These structures are used to fit new parameters :math:`\mathbf{x}_\text{new}`.
In order for the algorithm to converge nicely we compute :math:`\mathbf{x}_1` as

.. math::
    \mathbf{x}_1 = \alpha\mathbf{x}_\text{new} + (1-\alpha)\mathbf{x}_0

Next structures are genrated using :math:`\Phi(\mathbf{x}_1)` and so on. The n:th
step in the algorithm would formally be

.. math::
    \mathbf{x}_{n+1} = \alpha \, \underset{\mathbf{x}}{\text{argmin}} (\left < (H - \Phi(\mathbf{x}))^2 \right >_{\Phi(\mathbf{x}_{n})}) + (1-\alpha)\mathbf{x}_{n}

where :math:`H` denotes the reference potential.


The self consistent phonons is run for 200, 500, 800, 1100 and 1400K. The
phonon dispersion is constructed for each temperature and a clear yet small
temperature dependency can be seen. This can be compared to the effective harmonic
models [link to ehm tutorial].

.. figure:: _static/self_consistent_phonons.svg

    Convergence of the harmonic parameters as a function of iterations (left) in the
    self consistent phonon algorithm for 1400K. Phonon
    dispersions for different temperatures (right).



Source code
-----------

.. |br| raw:: html

   <br />

.. container:: toggle

    .. container:: header

       Prepare data |br|
       ``tutorial/advanced/self_consistent_phonons/run_self_consistent_phonons.py``

    .. literalinclude:: ../../../tutorial/advanced/anharmonic_energy_surface/prepare_data.py
