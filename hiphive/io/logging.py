import logging
import sys


hiphive_logger = logging.getLogger('hiphive')
# Will process all levels (lowest is debug=10)
hiphive_logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler(sys.stdout)
hiphive_logger.addHandler(ch)
