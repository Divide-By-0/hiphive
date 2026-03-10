"""
Tests building CS, FCP, SC for a few different crystal structures.
"""

import numpy as np
import pytest

from ase.build import bulk
from hiphive import ClusterSpace, StructureContainer, ForceConstantPotential


def generate_supercell(prim, repeat=(4, 4, 5)):
    """ Generates supercell given a primitive object """
    supercell = prim.repeat(repeat)

    displacements = np.random.random((supercell.positions.shape))
    forces = np.random.random((supercell.positions.shape))
    supercell.new_array('displacements', displacements)
    supercell.new_array('forces', forces)

    # rotate supercell
    supercell.rotate(63.142, v=(1, 2, 3), rotate_cell=True)
    return supercell


MONOATOMIC = ['sc', 'bcc', 'fcc', 'hcp', 'diamond']
BINARY = ['rocksalt', 'zincblende', 'cesiumchloride', 'wurtzite']


@pytest.fixture(params=MONOATOMIC, ids=MONOATOMIC)
def monoatomic_crystal(request):
    prim = bulk('Ta', request.param, a=3.0)
    return prim, generate_supercell(prim)


@pytest.fixture(params=BINARY, ids=BINARY)
def binary_crystal(request):
    prim = bulk('NaCl', request.param, a=3.0)
    return prim, generate_supercell(prim)


@pytest.mark.parametrize('crystal', MONOATOMIC)
def test_cluster_space_monoatomic(crystal):
    prim = bulk('Ta', crystal, a=3.0)
    ClusterSpace(prim, [3.5])


@pytest.mark.parametrize('crystal', BINARY)
def test_cluster_space_binary(crystal):
    prim = bulk('NaCl', crystal, a=3.0)
    ClusterSpace(prim, [3.5])


@pytest.mark.parametrize('crystal', MONOATOMIC)
def test_structure_container_monoatomic(crystal):
    prim = bulk('Ta', crystal, a=3.0)
    cs = ClusterSpace(prim, [3.5])
    sc = StructureContainer(cs)
    sc.add_structure(generate_supercell(prim))


@pytest.mark.parametrize('crystal', BINARY)
def test_structure_container_binary(crystal):
    prim = bulk('NaCl', crystal, a=3.0)
    cs = ClusterSpace(prim, [3.5])
    sc = StructureContainer(cs)
    sc.add_structure(generate_supercell(prim))


@pytest.mark.parametrize('crystal', MONOATOMIC)
def test_force_constant_potential_monoatomic(crystal):
    prim = bulk('Ta', crystal, a=3.0)
    cs = ClusterSpace(prim, [3.5])
    ForceConstantPotential(cs, np.random.random(cs.n_dofs))


@pytest.mark.parametrize('crystal', BINARY)
def test_force_constant_potential_binary(crystal):
    prim = bulk('NaCl', crystal, a=3.0)
    cs = ClusterSpace(prim, [3.5])
    ForceConstantPotential(cs, np.random.random(cs.n_dofs))
