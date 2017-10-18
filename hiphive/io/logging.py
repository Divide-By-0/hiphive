import logging
import sys
hiphive_logger = logging.getLogger('hiphive')
hiphive_logger.setLevel(logging.DEBUG) # Will process all levels (lowest is debug=10)
ch = logging.StreamHandler(sys.stdout)
hiphive_logger.addHandler(ch)


