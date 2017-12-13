.. _background:
.. index:: Background

Background
**********

Force constants
===============

.. _displacement_vector:

Commonly descriptions of the vibrational dynamics of a crystal start with a
Taylor expansion of the potential energy of the system in terms of the ionic
displacements :math:`u_i` away from a set of static equilibrium positions
:math:`R_i`

.. math::
    H = H_0
    + \Phi_i^\alpha u^\alpha_i
    + \frac{1}{2}\Phi_{ij}^{\alpha\beta} u^\alpha_i u^\beta_j
    + \frac{1}{3!}\Phi_{ijk}^{\alpha\beta\gamma} u^\alpha_i u^\beta_j u^\gamma_k
    + \dots

Here, the Einstein summation convention applies for all repeated indices. Roman
letters denote atom labels while Greek letters denote the Cartesian directions
:math:`\alpha={x,y,z}`. The first term :math:`H_0` is a constant energy shift
and can thus be chosen as the reference for a particular equilibrium lattice.
The second term also vanishes since the expansion is carried around the static
equilibrium positions, for which the forces vanish by definition.

The expansion coefficients :math:`\Phi` are the so-called force constants. They
relate the displacements :math:`u_i` not only to the potential energy :math:`H`
of the system but also the atomic forces :math:`F_i^\alpha` according to

.. math::
   F_i^\alpha
   = \Phi_{ij}^{\alpha\beta} u^\beta_j
   - \frac{1}{2}\Phi_{ijk}^{\alpha\beta\gamma} u^\beta_j u^\gamma_k
   - \dots

The force constants encode essential information about the vibrational
properties of a system and form the basis for a systematic treatment of the
lattice dynamics in terms of phonons. An extensive description of phonon theory
can be found for example in the classic text books by Ziman [Zim60]_, Wallace
[Wal98]_, or Born and Huang [BorHua98]_. A more recent review including
applications has been provided by Fultz [Ful10]_.


Calculating force constants
===========================

The calculation of the force constants commonly represents the computationally
most demanding task in a theoretical analysis of the lattice dynamics of a
system. As indicated in the :ref:`background section <background>`, it is
possible to obtain the force constants via a direct (real space) approach using
simple finite differences. For example in the case of the second order force
constant matrix (using for simplicity a forward difference)

.. math::

    \Phi_{ij}^{\alpha\beta}
    = \frac{\partial^2 H}{\partial u_i^\alpha \partial u_j^\beta}
    = - \frac{\partial F_i^\alpha}{\partial u_j^\beta}
    \approx - \frac{\partial F_i^\alpha(h) - F_i^\alpha(0)}{h},

where :math:`h` denotes a finite displacement of atom :math:`j` along the
Cartesian direction :math:`\beta`. While this approach can be readily extended
to higher order differences, the number of calculations needed quickly explodes
even if the crystal symmetry and intrinsic symmetries of the force constant
tensors are taken into account.

.. figure:: _static/background.svg

  Number of irreducible parameters as a function of cutoff radius for FCC Al.

To circumvent this problem :program:`HiPhive` takes a slightly different
approach. Instead of *systematically* computing all terms (equivalent to an
enumeration of the terms) it treats the elements of the force constant tensors
as fit parameters and uses machine learning algorithms to obtain sparse
solutions. This is in the spirit of the :term:`compressive sensing` approach
[CanWak08]_ previously advocated for lattice dynamics [AndSanAsp12]_,
[ZhoNieXia14]_, [SanAndAsp15]_. The present approach is, however, not
restricted to a specific optimization strategy. Rather :program:`HiPhive` can
be interfaced with various optimization packages available as Python libraries,
including but not limited to `scipy <https://www.scipy.org/>`_, `scitkit-learn
<http://scikit-learn.org/>`_, or `TensorFlow <https://www.tensorflow.org/>`_.
This includes for example :term:`kernel ridge regression`, :term:`compressive
sensing`, or conventional :math:`\ell_2`-norm based local minimization
techniques.

:program:`HiPhive` exploits crystal symmetries (via `spglib
<https://atztogo.github.io/spglib/>`_) to minimize the number of independent
parameters and has been designed for flexibility and execution speed (although
it is currently not fully optimized). The implementation focuses on the
handling of the force constants and provides interfaces to other codes and
libraries to carry out further analysis, including but not limited to

* the
  `atomic simulation environment <https://wiki.fysik.dtu.dk/ase/index.html>`_
  (e.g., for molecular dynamics simulations)
* `dynasor <https://dynasor.gitlab.io/dynasor/.test/userguide>`_ (e.g., for
  obtaining temperature dependent phonon frequencies and life times)
* `phonopy <https://atztogo.github.io/phonopy/>`_ (for analyzing harmonic
  phonons properties)
* `phono3py <https://atztogo.github.io/phono3py/>`_ (for phonon lifetimes in
  the perturbative limit and Boltzmann transport theory)
* `shengBTE <http://www.shengbte.org/>`_ (for phonon lifetimes in the
  perturbative limit and Boltzmann transport theory)


Key concepts
============

From a user perspective the most important entities in :program:`HiPhive` are

* force constant potentials (FCP; :class:`ForceConstantPotential
  <hiphive.ForceConstantPotential>`),
* force constant models (FCM; :class:`ForceConstantModel
  <hiphive.ForceConstantModel>`), and
* fit jobs (:class:`HiPhive <hiphive.HiPhive>`)


Force constant potentials
-------------------------

A force constant potential (FCP) comprises

* a primitive structure,

* a set of clusters, the order and range of which corresponds to the cutoff
  radii specified during initialization, as well as

* a set of irreducible parameters that correspond to elements of the force
  constant matrices.

It is represented by objects of the :class:`ForceConstantPotential
<hiphive.ForceConstantPotential>` class. The parameters of a FCP are usually
trained (fitted) using a set of training structures.

Force constant models
---------------------

A force constant model (FCM), which is represented by objects of the
:class:`ForceConstantModel <hiphive.ForceConstantModel>` class, can be regarded
as a mapping of a FCP onto a supercell of the underlying primitive cell). It
can be used to predict the forces for any displacement pattern imposed on the
supercell. Accordingly, it is for example suitable for running molecular
dynamics (MD) simulations via the :class:`ASE calculator
<ase_calculator.ForceConstantCalculator>`.

Fit job
-------

A fit job serves as a container that collects the elements needed for training
a force constant potential. It comprises a set of structures and handles the
calculation of their :ref:`fit matrices <fit_matrix>`. Furthermore, it provides
a number of functions for that simplify training and analysis of the force
constant potential.


Workflow
========

The typical workflow involves the following steps

#. initialize a :class:`ForceConstantPotential
   <hiphive.ForceConstantPotential>` object by providing a primitive lattice as
   well as cutoff radii
#. initialize a :class:`HiPhive <hiphive.HiPhive>` object and add a set of
   training set structures
#. fit the parameters of the FCP

At this point one take different avenues including for example

* mapping the FCP onto a :class:`ForceConstantModel
  <hiphive.ForceConstantModel>` object and running an MD simulation or
* writing the force constant matrices to file and using other tools such as
  `phonopy <https://atztogo.github.io/phonopy/>`_, `phono3py
  <https://atztogo.github.io/phono3py/>`_ or `shengBTE
  <http://www.shengbte.org/>`_ for further analysis.

The workflow is illustrated in detail including code snippets in the
:ref:`tutorial section <tutorial>` while full examples can be found in the
:ref:`examples section <examples>`.
