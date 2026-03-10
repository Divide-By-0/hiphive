import numpy as np
import tempfile
import pytest

from ase.build import bulk
from hiphive import ClusterSpace
from hiphive.force_constant_model import ForceConstantModel
from hiphive.input_output.phonopy import read_phonopy_fc2, write_phonopy_fc2, \
    read_phonopy_fc3, write_phonopy_fc3, _filename_to_format


@pytest.fixture(scope='module')
def phonopy_fcs():
    prim = bulk('Ti')
    supercell = prim.repeat((4, 4, 2))
    cs = ClusterSpace(prim, [4.0, 4.0])
    parameters = np.random.normal(0.0, 1.0, (cs.n_dofs,))
    fcm = ForceConstantModel(supercell, cs)
    fcm.parameters = parameters
    fcs = fcm.get_force_constants()
    return fcs, fcs.get_fc_array(order=2), fcs.get_fc_array(order=3)


@pytest.mark.parametrize('use_fcs', [False, True], ids=['fc2_array', 'fcs_object'])
def test_fc2(phonopy_fcs, use_fcs):
    fcs, fc2, fc3 = phonopy_fcs
    fc_input = fcs if use_fcs else fc2

    with tempfile.NamedTemporaryFile() as f:
        write_phonopy_fc2(f.name, fc_input, format='text')
        fc2_read = read_phonopy_fc2(f.name, format='text')
    np.testing.assert_almost_equal(fc2_read, fc2)

    with tempfile.NamedTemporaryFile() as f:
        write_phonopy_fc2(f.name, fc_input, format='hdf5')
        fc2_read = read_phonopy_fc2(f.name, format='hdf5')
    np.testing.assert_almost_equal(fc2_read, fc2)

    with tempfile.NamedTemporaryFile(suffix='.hdf5') as f:
        write_phonopy_fc2(f.name, fc2)
        fc2_read = read_phonopy_fc2(f.name)
        np.testing.assert_almost_equal(fc2_read, fc2)

        with pytest.raises(ValueError):
            write_phonopy_fc2(f.name, fc2, format='vasp')
        with pytest.raises(ValueError):
            read_phonopy_fc2(f.name, format='vasp')

        with pytest.raises(ValueError):
            write_phonopy_fc2(f.name, fc3, format='text')

        for fc_input in [fc2.tolist(), fcs.get_fc_dict()]:
            with pytest.raises(TypeError):
                write_phonopy_fc2(f.name, fc_input, format='text')


@pytest.mark.parametrize('use_fcs', [False, True], ids=['fc3_array', 'fcs_object'])
def test_fc3(phonopy_fcs, use_fcs):
    fcs, fc2, fc3 = phonopy_fcs
    fc_input = fcs if use_fcs else fc3

    with tempfile.NamedTemporaryFile() as f:
        write_phonopy_fc3(f.name, fc_input)
        fc3_read = read_phonopy_fc3(f.name)
    np.testing.assert_almost_equal(fc3_read, fc3)

    with tempfile.NamedTemporaryFile() as f:
        with pytest.raises(ValueError):
            write_phonopy_fc3(f.name, fc2)

        for fc_input in [fc2.tolist(), fcs.get_fc_dict()]:
            with pytest.raises(TypeError):
                write_phonopy_fc3(f.name, fc_input)


def test_filename_to_format():
    assert _filename_to_format('FORCE_CONSTANTS') == 'text'

    assert _filename_to_format('fc2.hdf5') == 'hdf5'
    assert _filename_to_format('qwerty1337.hdf5') == 'hdf5'
    assert _filename_to_format('asd/bsd/csd.hdf5') == 'hdf5'


@pytest.mark.parametrize('fname', ['asd', 'fc2', 'fc3.pickle'])
def test_filename_to_format_invalid(fname):
    with pytest.raises(ValueError):
        _filename_to_format(fname)
