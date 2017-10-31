from hiphive.core.structure_container import StructureContainer
from ase.build import bulk
from ase.calculators.emt import EMT


atoms_ideal = bulk('Al', 'fcc', a=4.05, cubic=True).repeat(4)
ideal_positions = atoms_ideal.get_positions()
calc = EMT()

supercells = []
for _ in range(5):
    atoms = atoms_ideal.copy()
    atoms.rattle(0.1)
    atoms.set_calculator(calc)
    atoms.new_array('forces', atoms.get_forces())
    atoms.new_array('displacements', atoms.positions - ideal_positions)
    atoms.positions = ideal_positions
    atoms.calc = None
    supercells.append(atoms)


sc = StructureContainer(None, supercells)