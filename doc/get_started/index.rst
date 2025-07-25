.. _get_started:

Get started
***********

:program:`hiphive` can be readily installed from PyPI or conda as described in the :ref:`installation section <installation>`.
An overview of the components of :program:`hiphive` and their relationships is provided in the :ref:`workflow section <workflow>`.
A short introduction to force expansion (FC) formalism and their extraction can be found in :ref:`this section <force_constants>`.

.. toctree::
   :caption: General
   :hidden:

   installation
   workflow
   force_constants


.. _tutorial:
.. index::
   single: Tutorial

The easiest way to get started with :program:`hiphive` is probably in the form of the tutorial provided below.
It serves as a hands-on introduction to :program:`hiPhive` and provides an overview of its key features.
Various topics topics are described in the `advanced topics section <advanced_topics>`_.

Additional fully fleshed out examples can be found in the `hiphive-examples repository <https://gitlab.com/materials-modeling/hiphive-examples/>`_.
The scripts and database that are required for this tutorial can be `downloaded as a single zip archive <tutorial.zip>`_.

.. note::

   For questions and help please use the `hiphive discussion forum on matsci.org <https://matsci.org/hiphive>`_.

.. toctree::
   :caption: Constructing a FC expansion

   prepare_reference_data
   construct_fcp

.. toctree::
   :caption: Using a FC expansion

   compute_harmonic_thermal_properties
   compute_third_order_properties
   run_fourth_order_MD
