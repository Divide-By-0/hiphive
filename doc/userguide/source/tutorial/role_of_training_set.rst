.. _tutorial_role_of_training_set:
.. highlight:: python
.. index::
   single: Tutorial; Role of training set
   single: Tutorial; Higher-order FCP

Role of training set
====================

In this section we will take a closer look at the role of the configurations
in the construction of harmonic :term:`force constant potentials <force
constant potential>` (FCP). In particular, we will demonstrate how accurate
second-order force constant matrices can be recovered using configurations with
randomized displacements.

The first part of the script is very similar to the example that we considered
in the previous section.

.. container:: toggle

    .. container:: header

       Code for preparations and setup

    .. literalinclude:: ../../../../tutorial/training_set.py
       :end-before: # End functions

Now we are in a position to train a FCP. In the previous example we used a
configuration with a single displacement corresponding to the configuration
requested by `phonpopy`. This time we will consider several configurations
:ref:`obtained by "rattling" the atoms <tutorial_prepare_reference_data>`.

As before we set up a  :class:`ForceConstantPotential
<hiphive.ForceConstantPotential>` object that is subsequently used to
initialize a :class:`HiPhive <hiphive.HiPhive>` object. We then add one
structure from the input database and train the FCP by calling the :func:`train
<hiphive.HiPhive.train>` function. This process is carried out for each of the
first five structures in our training database and for each structure we
compute the relative deviation from the `phonopy` force constant matrix.

.. literalinclude:: ../../../../tutorial/training_set.py
   :start-after: # Start training_harmonic
   :end-before: # End training_harmonic

One observes that while the FCP obtained using the minimally displaced
structure (#1) matches the reference data exactly, for the other structures the
relative deviation is about 2 to 4%. This is largely due to the fact that the
displacements are larger (the initial rattle parameter was 0.05 Å) and
accordingly anharmonic contributions to the forces are notable.

Indeed already upon inclusion of third order terms the agreement for the second
order force constant matrix becomes notably better

.. container:: toggle

    .. container:: header

       Training third-order model

    .. literalinclude:: ../../../../tutorial/training_set.py
       :start-after: # Start training_thirdorder
       :end-before: # End training_thirdorder

and the agreement becomes actually very good once fourth order terms are added.

.. container:: toggle

    .. container:: header

       Training fourth-order model

    .. literalinclude:: ../../../../tutorial/training_set.py
       :start-after: # Start training_fourthorder
       :end-before: # End training_fourthorder

For comparison here is an overview of the results:

========= ========= ============= =================
Structure 2nd order 2nd+3rd order 2nd+3rd+4th order
========= ========= ============= =================
1         0.00005   0.00005       0.00005
2         0.02105   0.01549       0.00256
3         0.04031   0.01551       0.00179
4         0.02962   0.02045       0.00269
5         0.02893   0.02154       0.00266
========= ========= ============= =================

By increasing the order of the FCP one can thus accurately recover the
second-order force constants even when using configurations with random
displacements. Remarkably we still employed only a single configuration for
training. While it has been established that second-order force constants can
be accurately recovered, it remains to determine to which extent the third and
fourth-order terms are reliable. This will be the subject of a later section in
this tutorial.


Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in `tutorial/training_set.py`.

    .. literalinclude:: ../../../../tutorial/training_set.py
