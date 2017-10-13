#!/usr/bin/env python

import re
import sys
from setuptools import setup, find_packages


if sys.version_info < (3, 0, 0, 'final', 0):
    raise SystemExit('Python 3.0 or later is required!')

with open('README.md') as fd:
    long_description = fd.read()

with open('hiphive/__init__.py') as fd:
    version = re.search("__version__ = '(.*)'", fd.read()).group(1)

with open('hiphive/__init__.py') as fd:
    maintainer = re.search("__maintainer__ = '(.*)'", fd.read()).group(1)

with open('hiphive/__init__.py') as fd:
    url = re.search("__url__ = '(.*)'", fd.read()).group(1)

with open('hiphive/__init__.py') as fd:
    description = re.search("__description__ = '(.*)'", fd.read()).group(1)

name = 'hiphive'  # PyPI name

# Linux-distributions may want to change the name:
if 0:
    name = 'python-hiphive'

setup(name=name,
      version=version,
      description=description,
      url=url,
      maintainer=maintainer,
      platforms=['unix'],
      install_requires=['numpy', 'spglib', 'ase'],
      packages=find_packages(),
      long_description=long_description,
      classifiers=[
          'Development Status :: 4 - Beta',
          'Operating System :: OS Independent',
          'Programming Language :: Python :: 3 :: Only',
          'Programming Language :: Python :: 3',
          'Programming Language :: Python :: 3.4',
          'Programming Language :: Python :: 3.5',
          'Programming Language :: Python :: 3.6',
          'Programming Language :: Python :: 3.7',
          'Intended Audience :: Science/Research',
          'License :: OSI Approved :: MIT License',
          'Topic :: Scientific/Engineering :: Physics'])
