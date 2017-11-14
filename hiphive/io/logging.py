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


#continuous = True

def set_config(filename=None, level=None, continuous=None):

    # If a filename is provided a logfile will be created
    if filename is not None:
        fh = logging.FileHandler(filename)
        hiphive_logger.addHandler(fh)
    
    if level is not None:
        hiphive_logger.setLevel(level)

#    if continuous is not None:
#        sys.modules[__name__].continuous = continuous
