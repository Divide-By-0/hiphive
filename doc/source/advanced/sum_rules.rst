.. _sum_rules:
.. highlight:: python
.. index::
   single: Sum rules


Sum rules
=========
In this tutorial we will look closer translational and rotational sum rules
and how to enforce these in :program:`hiphive`.


Translational sum rules are something like.

.. math::
    \sum_i \Phi_ij = 0

There are also sum rules ensuring that the force constants are invariant under
rigid rotations. In :program:`hiphive` we consider two such sum rules, namely
Huang and Born-Huang which are defined as

.. math::
    \sum_i \Phi_ij = 0

and 

.. math::
    \sum_i \Phi_ij = 0


MoS2 monolayer
==============
We will use a MoS2 monolayer to showcase the sum rules. DFT forces are supplied
in the `MoS2_rattled_structures.extxyz` file.


.. figure:: _static/MoS2_phonon_dispersion.svg

    Phonon dispersion for MoS2 close to the gamma point with different
    sum rules being enforced.



Source code
-----------

.. |br| raw:: html

   <br />

.. container:: toggle

    .. container:: header

       Prepare data |br|
       ``tutorial/advanced/rotational_sum_rules/setup_structure_container.py``

    .. literalinclude:: ../../../tutorial/advanced/rotational_sum_rules/setup_structure_container.py
