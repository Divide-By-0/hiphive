.. _tutorial_restart:
.. highlight:: python
.. index::
   single: Tutorial; Restart feature

Restart feature
===============

As pointed in the previous sections of this tutorial, the construction of the
fit matrices can be relatively time consuming, especially when including higher
order terms and/or for larger systems. If one wants to test for
example different optimization methods it is therefore desirable not to have
repeat this task needlessly. To this end, :program:`HiPhive` provides a simple
restart facility that is embedded in the :class:`HiPhive <hiphive.HiPhive>`
class.

Saving a fit job
----------------

The following code snippet sets up a fit job based on a simple second\-order
force constant potential. It then uses the :func:`save_to_file
<hiphive.HiPhive.save_to_file>` function to write the current state of the fit
job to a file.

.. literalinclude:: ../../../../tutorial/restart_feature.py
   :start-after: # Start set up fit job from scratch
   :end-before: # End set up fit job from scratch

Restoring a fit job
-------------------

After deleting the :class:`HiPhive <hiphive.HiPhive>` object (`del hp`), the
fit job can be restored from file using the :func:`load_from_file
<hiphive.HiPhive.load_from_file>` function as demonstrated by the following
code block.

.. literalinclude:: ../../../../tutorial/restart_feature.py
   :start-after: # Start load fit job from file
   :end-before: # End load fit job from file


Source code
-----------

.. container:: toggle

    .. container:: header

       The complete source code is available in `tutorial/restart_feature.py`

    .. literalinclude:: ../../../../tutorial/restart_feature.py
