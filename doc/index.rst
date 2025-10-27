.. raw:: html

  <p>
  <a href="https://badge.fury.io/py/hiphive"><img src="https://badge.fury.io/py/hiphive.svg" alt="PyPI version" height="18"></a>
  <a href="https://anaconda.org/conda-forge/hiphive"><img src="https://anaconda.org/conda-forge/hiphive/badges/version.svg" alt="anaconda" height="18"></a>
  <a href="https://doi.org/10.5281/zenodo.7938851"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.7938851.svg" alt="zenodo" height="18"></a>
  </p>


hiPhive — High-order force constants for the masses
**************************************************************

:program:`hiPhive` (`pronounced /haɪ faɪv/ <https://xkcd.com/148/>`_) is a tool for efficiently extracting interatomic :ref:`force constants (FCs) <force_constants>` from atomistic simulations, most commonly density functional theory calculations, including higher-order FCs in large and/or low-symmetry systems.
It is written in Python, which allows easy integration with countless first-principles codes and analysis tools accessible in Python, and allows for a simple and intuitive user interface.
The FCs enable one to compute a variety of thermodynamic properties, including, e.g., phonon dispersions, free energies, thermal conductivities or defect lineshapes.

.. grid:: 1 2 2 4
   :gutter: 2

   .. grid-item-card:: Phonon dispersions
      :link: http://doi.org/10.1103/PhysRevB.100.045206

      .. image:: _static/LinBroFra19-example.png
         :alt: Phonon dispersion of a clathrate
         :width: 75%

   .. grid-item-card:: Temperature effects
      :link: http://doi.org/10.1038/s42005-023-01297-8

      .. image:: _static/FraRosEri23-example.png
         :alt: Self-consistent phonons in a halide perovskite
         :width: 100%

   .. grid-item-card:: Thermal conductivity
      :link: http://doi.org/10.1002/adts.202100217

      .. image:: _static/BroHasFan21-example.png
         :alt: Thermal conductivity in MoS2
         :width: 100%

   .. grid-item-card:: Defect lineshapes
      :link: http://doi.org/10.1103/PhysRevB.103.115421

      .. image:: _static/LinWieErh21-example.png
         :alt: Defect lineshapes in hexagonal boron nitride
         :width: 65%


:program:`hiPhive` does not rely on a specific type of input configuration (e.g., enumerated displacements or configurations from molecular dynamics simulations).
Rather it employs advanced optimization techniques that are designed to find sparse solutions, which in the present case reflect the short-range nature of the FCs.
If the input configurations are constructed *sensibly* this approach allows one to obtain FCs using a much smaller number of input configurations and thus to reduce the computational effort, usually in the form of density functional theory calculations, considerably.
This approach becomes genuinely advantageous already for obtaining second-order FCs in large and/or low symmetry systems (defects, interfaces, surfaces, large unit cells etc).
:program:`hiPhive` truly excels when it comes to higher order FCs, for which a strict enumeration scheme quickly leads to an explosion of displacement calculations.

In addition to a comprehensive introduction provided in the :ref:`get started <get_started>` section, a number of extensive example applications are available in the `hiphive-examples repository <https://gitlab.com/materials-modeling/hiphive-examples/>`_.
The following snippet illustrates the construction of a force constant potential object (``fcp``), which can be subsequently used, e.g., for generating phonon dispersions, computing phonon lifetimes, or running molecular dynamics simulations::

    cs = ClusterSpace(ideal_cell, cutoffs=[6.0, 4.5])
    sc = StructureContainer(cs)
    for atoms in list_of_training_structures:
        sc.add_structure(atoms)
    opt = Optimizer(sc.get_fit_data())
    opt.train()
    fcp = ForceConstantPotential(cs, opt.parameters)

:program:`hiPhive` has been developed at the `Department of Physics <https://www.chalmers.se/en/departments/physics/Pages/default.aspx>`_ of `Chalmers University of Technology <https://www.chalmers.se/>`_ (Gothenburg, Sweden) in the `Condensed Matter and Materials Theory division <http://www.materialsmodeling.org>`_.
:program:`hiPhive` and its development are hosted on `gitlab <https://gitlab.com/materials-modeling/hiphive>`_.

.. note::
   
   For questions and help please use the `hiphive discussion forum on matsci.org <https://matsci.org/hiphive>`_.
   Please consult the :ref:`credits page <credits>` for information on how to cite :program:`hiphive`.


.. toctree::
   :hidden:

   get_started/index
   advanced_topics/index
   moduleref/index
   credits
   backmatter/index
