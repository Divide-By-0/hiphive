# Base image
FROM ubuntu:18.10

# Install required packages
RUN apt-get update -qy
RUN apt-get upgrade -qy

RUN apt-get install -qy \
    	    python3-dev \
       	    python3-pip

RUN apt-get install -qy \
            graphviz

# Set up Python3 packages via pip
RUN pip3 install --upgrade \
    	 pip \
	 setuptools

RUN pip3 install \
    	 ase \
	 h5py \
         numba \
	 numpy \
         scikit-learn \
	 scipy \
         sympy \
         spglib

RUN pip3 install \
         coverage \
         flake8

RUN pip3 install \
         sphinx-rtd-theme \
         sphinxcontrib-bibtex \
         sphinx_sitemap

