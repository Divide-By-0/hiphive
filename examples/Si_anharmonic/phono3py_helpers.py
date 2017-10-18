"""

Collection of phonopy and phono3py helper functions for either running
calculations or parsing output from calculations

"""
import os

from ase.io import read


def write_vaspruns(out_dir, poscars, calc, translate=False):
    """ For each poscar in poscars writes a vasprun file with forces.
    Calc is used to compute forces for poscars.

    Parameters
    ----------
    out_dir (str): Output directory
    poscars (list or str): List of poscars or just single poscar
        should be named according to phonopy convention i.e. POSCAR-005
    calc (ase-calculator): Calculator for computing forces

    """

    # if poscars is single file
    if isinstance(poscars, str):
        poscar_list = [poscars]
    else:
        poscar_list = poscars

    for poscar in poscar_list:
        poscar_number = poscar.split('-')[-1]
        vasprun_name = 'vasprun.xml-%s' % poscar_number
        atoms = read(poscar)
        if translate:
            atoms.translate([0.1, 0.2, 0.3])
            atoms.wrap()
        atoms.set_calculator(calc)
        forces = atoms.get_forces()
        write_vasprun(os.path.join(out_dir, vasprun_name), forces)


def write_vasprun(file_name, forces):
    """ Writes dummy vasprun file with only forces """

    f = open(file_name, 'w')
    f.write('<?xml version="1.0" encoding="ISO-8859-1"?>\n')
    f.write('<modelling>\n')

    f.write(' <generator>\n')
    f.write('  <i name="version" type="string">4.6.35 </i>\n')
    f.write('</generator>\n')

    f.write(' <calculation>\n')

    f.write('  <varray name="forces" >\n')
    for force in forces:
        f.write('  <v>%16.12f   %16.12f   %16.12f </v>\n'
                % (force[0], force[1], force[2]))
    f.write('  </varray>\n')

    f.write(' </calculation>\n')
    f.write('</modelling>\n')

    f.close()
