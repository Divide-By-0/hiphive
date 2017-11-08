import logging
import sys


hiphive_logger = logging.getLogger('hiphive')
# Will process all levels of INFO or higher
hiphive_logger.setLevel(logging.DEBUG)
hiphive_logger.propagate = False
ch = logging.StreamHandler(sys.stdout)
hiphive_logger.addHandler(ch)

def set_logfile(filename):
    fh = logging.FileHandler(filename)
    hiphive_logger.addHandler(fh)



