# Base image
FROM ubuntu:18.10

# Install required packages
RUN \
  apt-get update -qy && \
  apt-get upgrade -qy && \
  apt-get install -qy \
    python3-dev \
    python3-pip \
    graphviz

# Set up Python3 packages via pip
RUN pip3 install --upgrade \
  pip \
  setuptools \
  \
  ase \
  h5py \
  numba \
  numpy \
  scikit-learn \
  scipy \
  sympy \
  spglib \
  \
  coverage \
  flake8 \
  \
  sphinx_autodoc_typehints \
  sphinx-rtd-theme \
  sphinx_sitemap \
  sphinxcontrib-bibtex
