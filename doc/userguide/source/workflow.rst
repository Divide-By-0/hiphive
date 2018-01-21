.. _workflow:
.. index:: Workflow

Workflow
********

.. figure:: _static/workflow.svg

  The :program:`HiPhive` workflow. :program:`HiPhive` classes are shown in
  blue, input parameters and data in orange, and external libraries are
  indicated in green.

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
