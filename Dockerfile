# Base image
FROM ubuntu:18.10

# Base packages
RUN \
  apt-get update -qy && \
  apt-get upgrade -qy && \
  apt-get install -qy \
    python3-dev \
    python3-pip \
    python3-flake8 \
    graphviz

# Set up Python3 packages via pip
RUN pip3 install --upgrade \
  pip \
  setuptools

# Tool for code coverage
RUN pip3 install --upgrade \
  coverage

# Packages needed for hiphive
RUN pip3 install --upgrade \
  ase \
  h5py \
  numba \
  numpy \
  scikit-learn \
  scipy \
  sympy \
  spglib

# Packages for building documentation
RUN pip3 install --upgrade \
  sphinx_autodoc_typehints \
  sphinx-rtd-theme \
  sphinx_sitemap \
  sphinxcontrib-bibtex

# Packages needed for phono3py compilation
RUN apt-get install -qy liblapack-dev liblapacke-dev libopenblas-dev

# Packages for running examples
RUN pip3 install --upgrade \
  pandas \
  phonopy==1.13.2 \
  phono3py==1.13.3.27
