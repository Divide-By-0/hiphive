""" This module contains functions and variables to control HiPhive's logging

* `hiphive_logger` - the module logger
* set_config - function to control level and logfile
"""

import logging
import sys


# This is the root logger of HiPhive
hiphive_logger = logging.getLogger('hiphive')

# Will process all levels of INFO or higher
hiphive_logger.setLevel(logging.INFO)

# If you know what you are doing you may set this to True
hiphive_logger.propagate = False

# The HiPhive logger will collect events from childs and the default behaviour
# is to print it directly to stdout
ch = logging.StreamHandler(sys.stdout)
hiphive_logger.addHandler(ch)


# continuous = True

def set_config(filename=None, level=None):  #, continuous=None):
    """ Alters the way logging is handled

    Parameters
    ----------
    filename : str
        The name of the file the log should be put
    level : int
        The loglevel. See the Python logging library for details
    """

    # If a filename is provided a logfile will be created
    if filename is not None:
        fh = logging.FileHandler(filename)
        hiphive_logger.addHandler(fh)

    if level is not None:
        hiphive_logger.setLevel(level)

#    if continuous is not None:
#        sys.modules[__name__].continuous = continuous
