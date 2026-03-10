import numpy as np
import tempfile

from ase.build import bulk
from hiphive import ClusterSpace
from hiphive.force_constant_model import ForceConstantModel
from hiphive.input_output.gpumd import write_fcp_txt, write_r0, _get_lookup_data_naive, \
    _get_lookup_data_smart

import pytest


@pytest.fixture(scope='module')
def fcs_and_supercell():
    prim = bulk('Ti')
    supercell = prim.repeat((4, 4, 2))
    cs = ClusterSpace(prim, [4.0, 4.0, 4.0], acoustic_sum_rules=False)
    parameters = np.exp(-np.arange(0, cs.n_dofs))
    fcm = ForceConstantModel(supercell, cs)
    fcm.parameters = parameters
    fcs = fcm.get_force_constants()
    return fcs, supercell


def test_write_fcs_gpumd(fcs_and_supercell):
    """ Tests write_fcs_gpumd writes correct FC lookup and cluster files. """
    fcs, _ = fcs_and_supercell
    tol = 1e-10
    for order in fcs.orders:
        cluster_lookup_ref, fc_lookup_ref = _get_lookup_data_smart(fcs, order, tol)

        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f1, \
                tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f2:
            fname_fc, fname_clusters = f1.name, f2.name

        fcs.write_to_GPUMD(fname_fc, fname_clusters, order=order)

        # --- validate FC lookup file ---
        with open(fname_fc) as fh:
            lines = [line.rstrip('\n') for line in fh]

        n_fc = int(lines[0])
        assert n_fc == len(fc_lookup_ref), f'order={order}: FC count mismatch in header'

        n_components = 3 ** order
        data_lines = [line for line in lines[2:] if line.strip()]
        assert len(data_lines) == n_fc * n_components, \
            f'order={order}: wrong number of FC data lines'

        fc_lookup_parsed = []
        for i in range(n_fc):
            tensor = np.zeros([3] * order)
            for j in range(n_components):
                parts = data_lines[i * n_components + j].split()
                xyz = tuple(int(x) for x in parts[:order])
                tensor[xyz] = float(parts[order])
            fc_lookup_parsed.append(tensor)

        for i, (fc_ref, fc_parsed) in enumerate(zip(fc_lookup_ref, fc_lookup_parsed)):
            np.testing.assert_allclose(fc_parsed, fc_ref, atol=1e-12,
                                       err_msg=f'order={order}: FC tensor {i} mismatch')

        # --- validate clusters file ---
        with open(fname_clusters) as fh:
            lines = [line.rstrip('\n') for line in fh]

        n_clusters = int(lines[0])
        assert n_clusters == len(cluster_lookup_ref), \
            f'order={order}: cluster count mismatch in header'

        cluster_lines = [line for line in lines[2:] if line.strip()]
        assert len(cluster_lines) == n_clusters

        for line in cluster_lines:
            parts = line.split()
            assert len(parts) == order + 1, \
                f'order={order}: wrong columns in cluster line: {line!r}'
            cluster = tuple(int(p) for p in parts[:order])
            fc_index = int(parts[order])
            assert cluster in cluster_lookup_ref, \
                f'order={order}: unexpected cluster {cluster}'
            assert fc_index == cluster_lookup_ref[cluster], \
                f'order={order}: wrong FC index for cluster {cluster}'


def test_write_fcp_txt():
    """ Tests that write_fcp_txt writes correct header lines and path. """
    with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
        fname = f.name

    write_fcp_txt(fname, 'path/to/fcs/', n_types=2, max_order=4)

    with open(fname) as f:
        lines = f.read().splitlines()

    assert lines[0] == 'fcp 2'
    assert lines[1] == '4 2'           # max_order, default heat_current_order
    assert lines[2] == 'path/to/fcs'  # trailing slash stripped


def test_write_r0(fcs_and_supercell):
    """ Tests that write_r0 writes one line per atom with correct positions. """
    _, supercell = fcs_and_supercell

    with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
        fname = f.name

    write_r0(fname, supercell)

    with open(fname) as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) == len(supercell), 'Number of lines must equal number of atoms'

    positions = np.array([[float(x) for x in line.split()] for line in lines])
    assert positions.shape == (len(supercell), 3)
    np.testing.assert_allclose(positions, supercell.positions, atol=1e-12)


def test_get_lookup_data(fcs_and_supercell):
    """ Tests get_lookup_data function. """
    fcs, _ = fcs_and_supercell
    tol = 1e-4

    for order in fcs.orders:
        clusters = [c for c in fcs._fc_dict.keys() if len(c) == order]
        c1, f1 = _get_lookup_data_naive(fcs, order, tol)
        c2, f2 = _get_lookup_data_smart(fcs, order, tol)

        assert len(c1) == len(c2)
        assert len(f1) == len(f2)

        for cluster_lookup, fc_lookup in zip([c1, c2], [f1, f2]):
            for c in clusters:
                fc_ref = fcs[c]
                if c not in cluster_lookup:
                    assert np.linalg.norm(fc_ref) < tol
                else:
                    fc = fc_lookup[cluster_lookup[c]]
                    assert np.linalg.norm(fc - fc_ref) < tol
