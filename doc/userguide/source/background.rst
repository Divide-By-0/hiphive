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
The second term vanishes since the expansion is carried around the static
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
system. The force constants can in principled be obtained via a direct (real
space) approach using simple finite differences. For example in the case of the
second order force constant matrix (using for simplicity a forward difference)

.. math::

    \Phi_{ij}^{\alpha\beta}
    = \frac{\partial^2 H}{\partial u_i^\alpha \partial u_j^\beta}
    = - \frac{\partial F_i^\alpha}{\partial u_j^\beta}
    \approx - \frac{\partial F_i^\alpha(h) - F_i^\alpha(0)}{h},

where :math:`h` denotes a finite displacement of atom :math:`j` along the
Cartesian direction :math:`\beta`. While this approach can be readily extended
to higher order differences, the number of calculations needed quickly
increases even if the crystal symmetry and intrinsic symmetries of the force
constant tensors are taken into account.

.. figure:: _static/background.svg

  Number of irreducible parameters as a function of cutoff radius for FCC Al.

To circumvent this problem :program:`HiPhive` takes a somewhat different
approach. Instead of *systematically* computing all terms (equivalent to an
enumeration of the terms) it treats the elements of the force constant tensors
as fit parameters and uses machine learning algorithms to obtain sparse
solutions. This is in the spirit of the :term:`compressive sensing` approach
[CanWak08]_ previously advocated for lattice dynamics [AndSanAsp12]_,
[ZhoNieXia14]_, [SanAndAsp15]_. The present approach is, however, not
restricted to a specific optimization strategy. Rather :program:`HiPhive` is
interfaced with `scitkit-learn <http://scikit-learn.org/>`_ and provides a
simple interface to several powerful optimization algorithms, including but not
limited to `LASSO <scikit-
learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html>`_,
`Bayesian ridge regression <http://scikit-
learn.org/stable/auto_examples/linear_model/plot_bayesian_ridge.html>`_,
`Bayesian Automatic Relevance Determination regression <http://scikit-
learn.org/stable/modules/generated/sklearn.linear_model.ARDRegression.html>`_
and conventional :math:`\ell_2`-norm based local minimization techniques.
Furthermore, it is straightforward to include other optimization algorithms
available via Python libraries such as e.g., `scipy <https://www.scipy.org/>`_
or `TensorFlow <https://www.tensorflow.org/>`_.

:program:`HiPhive` exploits crystal symmetries (via `spglib
<https://atztogo.github.io/spglib/>`_) to minimize the number of
independent parameters and has been designed for flexibility while
maintaining a high execution speed. The implementation focuses on the
handling of the force constants and provides interfaces to other codes
and libraries for carrying out further analysis, including

* the
  `atomic simulation environment <https://wiki.fysik.dtu.dk/ase/index.html>`_
  (e.g., for molecular dynamics simulations)
* `dynasor <https://dynasor.materialsmodeling.org>`_ (e.g., for
  obtaining temperature dependent phonon frequencies and life times)
* `phonopy <https://atztogo.github.io/phonopy/>`_ (for analyzing harmonic
  phonons properties)
* `phono3py <https://atztogo.github.io/phono3py/>`_ (for phonon lifetimes in
  the perturbative limit and Boltzmann transport theory)
* `shengBTE <http://www.shengbte.org/>`_ (for phonon lifetimes in the
  perturbative limit and Boltzmann transport theory)


Key concepts
============

From a user perspective the most important entities :program:`HiPhive` are:

.. _cluster_space:

* A **cluster space** (represented by the :class:`ClusterSpace
  <hiphive.ClusterSpace>` class) is defined by providing a prototype structure
  along with a set of cutoffs for each (cluster) order to be included as
  demonstrated in the tutorial section that illustrates the :ref:`construction
  of a force constant potential <tutorial_construct_fcp>`. It contains the set
  of clusters (pairs, triplets, quadruplets etc) and orbits into which a
  prototype structure can be decomposed. (An orbit is a set of symmetry
  equivalent clusters, see Figure below). A cluster space furthermore contains
  information pertaining to the symmetry operations that connect the clusters
  belonging to the same orbit and that ultimately define the relation between
  the parameters of a :ref:`force constant potential
  <force_constant_potential>` and the force constants.

.. todo:: insert figure that schematically shows clusters and orbits (and symmetry operations)

.. _structure_container:

* A **structure container** (represented by the :class:`StructureContainer
  <hiphive.StructureContainer>` class) is a collection of structures along with
  their decomposition into a specific :ref:`cluster space <cluster_space>`.
  Structure containers allow one to easily compile structures for training and
  validation as demonstrated in the tutorial on :ref:`force constant potential
  construction <tutorial_construct_fcp>`.

* **Optimizers** allow one to train the parameters associated with each
  :term:`orbit` in the :ref:`cluster space <cluster_space>`. They are available
  in the form of optimizer classes such as
  :class:`Optimizer <hiphive.fitting.Optimizer>`,
  :class:`EnsembleOptimizer <hiphive.fitting.EnsembleOptimizer>`, or
  :class:`CrossValidationEstimator <hiphive.fitting.CrossValidationEstimator>`.

.. _force_constant_potential:

* A **force constant potential** (FCP; represented by the
  :class:`ForceConstantPotential <hiphive.ForceConstantPotential>` class)
  is obtained by combining a cluster space with a set of parameters as
  illustrated in the tutorial on :ref:`force constant potential construction
  <tutorial_construct_fcp>`.
  FCPs are the main output of the :program:`HiPhive` model construction cycle.
  While they are specific for a given prototype structure and cluster space
  they are *not* tied to a specific supercell of the prototype structure.

* **Force constant matrices** (represented by the :class:`ForceConstants
  <hiphive.ForceConstants>` class) are obtained by applying an FCP to a
  specific supercell structure. This allows one to conduct further analyses
  e.g., via `phonopy <https://atztogo.github.io/phonopy/>`_, `phono3py
  <https://atztogo.github.io/phono3py/>`_ or `shengBTE
  <http://www.shengbte.org/>`_. This functionality is demonstrated for example
  in the tutorials on :ref:`thermal properties in the harmonic approximations
  <tutorial_harmonic_thermal_properties>` and :ref:`phonon lifetimes
  <tutorial_phonon_lifetimes>`.

* An `ASE <https://wiki.fysik.dtu.dk/ase/index.html>`_ **calculator** object
  (provided by the :class:`ForceConstantCalculator
  <hiphive.calculators.ForceConstantCalculator>` class) can be generated by
  applying an FCP to a specific supercell and can be subsequently employed to
  carry out e.g., molecular dynamics (MD) simulations (see :ref:`the MD
  tutorial section <tutorial_molecular_dynamics_simulations>`).


Workflow
========

The typical workflow involves the following steps

#. initialize a :class:`ClusterSpace
   <hiphive.ClusterSpace>` object by providing a primitive lattice as
   well as cutoff radii for clusters of different orders
#. initialize a :class:`StructureContainer <hiphive.StructureContainer>` object
   using the cluster space created previously and add a set of structures for
   training and validation
#. fit the parameters using one of the optimizer classes, i.e.
   :class:`Optimizer <hiphive.fitting.Optimizer>`,
   :class:`EnsembleOptimizer <hiphive.fitting.EnsembleOptimizer>`, or
   :class:`CrossValidationEstimator <hiphive.fitting.CrossValidationEstimator>`
#. construct a :class:`ForceConstantPotential <hiphive.ForceConstantPotential>`
   object by combining the cluster space with a set of parameters

The final FCP can be used in a number of ways. For example one can

* create :class:`ForceConstants <hiphive.ForceConstants>` object and analyze
  the force constants using `phonopy <https://atztogo.github.io/phonopy/>`_,
  `phono3py <https://atztogo.github.io/phono3py/>`_ or `shengBTE
  <http://www.shengbte.org/>`_, or

* create an ASE calculator object using the :class:`ForceConstantCalculator
  <hiphive.calculators.ForceConstantCalculator>` class and run molecular
  dynamics simulations, from which one can extract various quantities including
  e.g., the thermal conductivity, phonon dispersions, phonon lifetimes, and
  free energies.

This basic workflow is illustrated in detail in the :ref:`tutorial section
<tutorial>`. Further applications are discussed in the :ref:`advanced topics
<advanced_topics>` section.
