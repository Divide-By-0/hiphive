.. _fcs_sensing:
.. highlight:: python
.. index::
   single: Force constant sensing

.. |br| raw:: html

  <br/>


Fitting an fcp to force constants
=================================
If there already exist force constants which can be reasonably spanned by a
cluster space there exists functionality to fit an ForceConstantPotential
directly::

    from hiphive.utilities import extract_parameters
    parameters = extract_parameters(fcs, cs)

Now a ForceConstantPotential can be created using the ClusterSpace and the
parameters::

    fcp = ForceConstantPotential(cs, parameters)

.. container:: toggle

    .. container:: header

       A worked out example can be found in |br|
       ``tests/integration/fcs_sensing.py``

    .. literalinclude:: ../../../tests/integration/fcs_sensing.py

