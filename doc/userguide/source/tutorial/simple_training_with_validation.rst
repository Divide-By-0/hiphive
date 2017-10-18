.. _tutorial_restart:
.. highlight:: python
.. index::
   single: Tutorial; Training and validation sets

Simplified training with validation
===================================

In :ref:`a previous tutorial <tutorial_fcp_advanced>` we explored the
convergence of the training process with the size of the training set. To that
end, we retrieved the fit matrix and employed the optimization routine
directly. This allowed us to use training and validation sets and adjust the
size of the training set.

The :class:`HiPhive <hiphive.HiPhive>` object provides a simplified way to
carry out such tasks, which will be briefly illustrate below. We first set up
a fit job for a second-order force constant potential for Al, which includes
five rattled structures.

.. literalinclude:: ../../../../tutorial/simple_training_with_validation.py
   :end-before: # End setup

Then we split the structures into a training set of three and a validation set
of two structures. To this end, we can employ the `training_structures` and
`validation_structures` keywords of the :func:`train <hiphive.HiPhive.train>`
function.

.. literalinclude:: ../../../../tutorial/simple_training_with_validation.py
   :start-after: # Start training 1
   :end-before: # End training 1

In order to conduct e.g., convergence studies or k-fold validation and
training, it is also possible to specify that only a fraction of the target
force components in the training set be used. This can be achieved by using the
`training_fraction` (and `validation_fraction`) keywords as illustrated by the
following code snippet.

.. literalinclude:: ../../../../tutorial/simple_training_with_validation.py
   :start-after: # Start training 2
   :end-before: # End training 2

In this context, it is also recommended to employ the `seed` keyword to specify
the seed for the pseudo random number generator (PRNG).


Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in `tutorial/simple_training_with_validation.py`

    .. literalinclude:: ../../../../tutorial/simple_training_with_validation.py
