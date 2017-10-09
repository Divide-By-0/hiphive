'''
Tests write and read lammps-dump with forces and displacements
'''
import tempfile
import os
import numpy as np
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from hiphive.io.lammps import write_lammps_dump_with_disp_forces, \
    read_forcedisp_dump


def compare_arrays(a1, a2, tol=1e-8):
    ''' Compares two arrays '''

    return np.linalg.norm(a1 - a2) < tol


def perform_lammps_io_test(atoms, tag=''):
    ''' Do a simple write read compare '''
    with tempfile.TemporaryDirectory() as test_dir:
        filename = os.path.join(test_dir, 'Al_lammps_dump')
        write_lammps_dump_with_disp_forces(filename, atoms)
        atoms_read = read_forcedisp_dump(filename)

        # Numbers
        assert np.all(atoms.numbers == atoms_read.numbers),\
            '%s: Atomic numbers did not match' % tag

        # Positions
        assert compare_arrays(atoms.positions, atoms_read.positions),\
            '%s: Positions did not match' % tag

        # Displacements
        assert compare_arrays(atoms.get_array('displacements'),
                              atoms_read.get_array('displacements')),\
            '%s: Displacements did not match' % tag

        # Forces
        if 'forces' in atoms.arrays.keys():

            assert compare_arrays(atoms.get_array('forces'),
                                  atoms_read.get_array('forces')),\
                '%s: Forces did not match' % tag
        else:
            forces = atoms.get_forces()
            assert compare_arrays(forces, atoms_read.get_array('forces')),\
                '%s: Forces did not match' % tag


# Cubic with forces as array
atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat(4)
atoms.new_array('displacements', np.random.random((len(atoms), 3)))
atoms.new_array('forces', np.random.random((len(atoms), 3)))
perform_lammps_io_test(atoms, tag='Cubic with force array')

# Cubic with calculator
atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat(4)
atoms.new_array('displacements', np.random.random((len(atoms), 3)))
forces = np.random.random((len(atoms), 3))
calc = SinglePointCalculator(atoms, forces=forces)
atoms.set_calculator(calc)
perform_lammps_io_test(atoms, tag='Cubic with calculator')


# Non-cubic with forces as array
atoms = bulk('Al', 'fcc', a=4.05, cubic=False).repeat(4)
atoms.new_array('displacements', np.random.random((len(atoms), 3)))
atoms.new_array('forces', np.random.random((len(atoms), 3)))
perform_lammps_io_test(atoms, tag='Non-cubic with force array')

# Non-cubic with calculator
atoms = bulk('Al', 'fcc', a=4.05, cubic=False).repeat(4)
atoms.new_array('displacements', np.random.random((len(atoms), 3)))
forces = np.random.random((len(atoms), 3))
calc = SinglePointCalculator(atoms, forces=forces)
atoms.set_calculator(calc)
perform_lammps_io_test(atoms, tag='Non-cubic with calculator')
