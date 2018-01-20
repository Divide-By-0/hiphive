.. _tutorial_prepare_reference_data:
.. highlight:: python
.. index::
   single: Tutorial; Preparing reference data

Preparation of reference data
=============================

Throughout the tutorial we will be using reference data for training and
comparison. The present section provides a short description of the code to
generate these data.


General preparations
--------------------

We first set a few parameters that define the structures to be generated. This
includes

* the size of the supercell (``cell_size``),
* the number of structures (``number_of_structures``),
* the standard deviation of the distribution of displacements (``rattle_std``),
* the minimum separation of any two atoms in the "rattled" structures
  (``minimum_distance``), and
* the name of the output file (``structures_fname``).

In addition, we specify a primitive structure and an :program:`ASE` calculator
object.

.. literalinclude:: ../../../../tutorial/basic/1_prepare_reference_data.py
   :end-before: # generate structures


Structure generation
--------------------

One could easily generate structures with randomized displacements by drawing
components of the atomic displacement vector from a normal distribution with a
specific standard deviation (``rattle_std``). This procedure, however, tends to
produce structures with some very large forces, which poorly mimic the
distribution of forces observed in molecular dynamics simulations.

.. figure:: ../advanced/_static/structure_generation_distributions.svg

  Distribution of forces for structures obtained by molecular
  dynamics (MD) simulation, standard rattle, as well as the Monte
  Carlo rattle procedure implemented by the
  :func:`generate_mc_rattled_structures
  <hiphive.structure_generation.generate_mc_rattled_structures>`
  function.  The scripts used for generating data and figure can be
  found in :ref:`an example of the advanced topics section
  <advanced_structure_generation>`.

The :func:`generate_mc_rattled_structures
<hiphive.structure_generation.generate_mc_rattled_structures>` function
provides a means to overcome this issue. It implements a simple Monte Carlo
procedure, which enforces a lower limit on any interatomic distance in the
final structure (``minimum_distance``). Here, it is used to generate structures
with randomized displacements. A more detailed discussion of this subject can
be found :ref:`here <advanced_structure_generation>`.

For each randomized structure we then use the effective medium theory (EMT)
calculator from :program:`ASE` to compute the atomic forces. The final set of
structures is written to file for later use. Here, he EMT calculator is
employed in order to obtain a self-contained example. In practice one would
most commonly employ more accurate methods such as density functional theory
(DFT) to obtain reference forces.

.. literalinclude:: ../../../../tutorial/basic/1_prepare_reference_data.py
   :start-after: # generate structures


Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in
       ``tutorial/basic/1_prepare_reference_data.py``

    .. literalinclude:: ../../../../tutorial/basic/1_prepare_reference_data.py
