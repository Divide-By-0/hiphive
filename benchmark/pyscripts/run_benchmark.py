"""
Runs all benchmarks
"""

import datetime


def parse_logfile(logfile):
    summary = dict()

    d1 = datetime.strptime('2018-01-12 19:19:48.786', '%Y-%m-%d %H:%M:%S.%f')
    d2 = datetime.strptime('2018-01-12 19:19:39.996', '%Y-%m-%d %H:%M:%S.%f')
    diff = d2-d1
    diff.total_seconds()

    return summary


def print_logfile_summary(summary):
    print(summary)

