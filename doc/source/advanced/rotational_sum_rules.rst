.. _sum_rules:
.. highlight:: python
.. index::
   single: Rotational sum rules


Rotational sum rules
====================

In this tutorial we will study the importance of rotational sum rules and how
they can be enforced in :program:`hiphive`. These sum rules can currently only be
applied to the second order force constants.

The rotational sum rules are dependent on the translational sum rule being
fulfilled, i.e.

.. math::
    \sum_i\Phi_{ij}^{\alpha\beta} = 0.

The first rotational sum rule we consider is the Born-Huang condition

.. math::
    \Phi_{ij}^{\alpha\beta}r_j^\gamma = \Phi_{ij}^{\alpha\gamma}r_j^\beta,

where :math:`r_j^\beta` is the position vector of atom
:math:`j`. Furthermore we consider the Huang invariances

.. math::
    \sum_{ij}\Phi_{ij}^{\alpha\beta}r_{ij}^\gamma r_{ij}^\delta
    = \sum_{ij}\Phi_{ij}^{\gamma\delta}r_{ij}^\alpha r_{ij}^\beta.



MoS<sub>2</sub> monolayer
-------------------------

We will use a MoS<sub>2</sub> monolayer to showcase the importance of
correctly imposing rotational sum rules, which are necessary in order
to correctly obtain a quadratic dispersion for the lowermost
transverse acoustic mode in the vicinity of the :math:`\Gamma`-point.

Forces from density functional theory (DFT) calculations are supplied
in the `MoS2_rattled_structures.extxyz` file.


.. figure:: _static/MoS2_phonon_dispersion.svg

    Phonon dispersion for MoS2 close to the gamma point with different
    sum rules being enforced. Here T denotes translational sum rules,
    BH Born-Huang and H Huang invariances.

It is evident from the figure that it is important to enfore both of
the aforementioned rotational sum rules in order to obtain a correct
dispersion.


Source code
-----------

.. |br| raw:: html

   <br />

.. container:: toggle

    .. container:: header

       setup structure container |br|
       ``tutorial/advanced/rotational_sum_rules/1_setup_structure_container.py``

    .. literalinclude:: ../../../tutorial/advanced/rotational_sum_rules/1_setup_structure_container.py

.. container:: toggle

    .. container:: header

       construct fcps with different sum rules imposed |br|
       ``tutorial/advanced/rotational_sum_rules/2_construct_fcps.py``

    .. literalinclude:: ../../../tutorial/advanced/rotational_sum_rules/2_construct_fcps.py

.. container:: toggle

    .. container:: header

       plot the phonon dispersion for each fcp |br|
       ``tutorial/advanced/rotational_sum_rules/3_plot_dispersions.py``

    .. literalinclude:: ../../../tutorial/advanced/rotational_sum_rules/3_plot_dispersions.py
