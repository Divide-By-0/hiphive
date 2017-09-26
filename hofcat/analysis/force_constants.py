import numpy as np
from string import ascii_lowercase, ascii_uppercase
from itertools import permutations


def get_fcs(fcm):
    """
    TODO: Replace this with something smarter
    """
    fcs = {}
    for i, cluster in enumerate(fcm.cluster_list):
        print('FCS ', i, '/', len(fcm.cluster_list), end='\r', flush=True)
        perms = set(list(permutations(cluster)))
        for p in perms:
            fcs[p] = fcm.get_eigentensor(p)
    return fcs


def symmetrize_fc(fc, tol=1e-10):
    """ Makes a symbolic symmetrization of a fc """

    fc_int = np.round(fc/tol).astype(int)

    fc_chars = np.empty(fc_int.shape, dtype=object).flatten()
    all_chars = ascii_lowercase + ascii_uppercase
    lookup_chars = {}
    for i, val in enumerate(fc_int.flatten()):
        if val == 0:
            fc_chars[i] = 0
        elif val in lookup_chars.keys():
            fc_chars[i] = lookup_chars[val]
        elif -val in lookup_chars.keys():
            fc_chars[i] = '-%s' % lookup_chars[-val]
        else:
            lookup_chars[val] = all_chars[len(lookup_chars.keys())]
            fc_chars[i] = lookup_chars[val]
    return fc_chars.reshape(fc_int.shape)
