from ase.build import bulk
from ase.calculators.emt import EMT
from hiphive import ClusterSpace, StructureContainer, ForceConstantPotential
from hiphive.fitting import Optimizer

# Parameters
cutoffs = [4.0, 4.0]
atoms = bulk('Al', cubic=True).repeat(3)
calc = EMT()

# Setup supercells
atoms2 = atoms.copy()
atoms2.set_calculator(calc)
atoms2.rattle(0.03)
atoms2.new_array('forces', atoms2.get_forces())
atoms2.new_array('displacements', atoms2.positions - atoms.get_positions())
atoms2.positions = atoms.get_positions()
atoms2.calc = None

atoms3 = atoms2.copy()
atoms3.arrays['forces'] *= 1.01

atoms4 = atoms2.copy()
atoms4.arrays['forces'] *= 1.01

# Setup HiPhive
cs = ClusterSpace(atoms, cutoffs)
print(cs)
sc = StructureContainer(cs)
print(sc)
sc.add_structure(atoms2, user_tag='atoms2')
sc.add_structure(atoms3, user_tag='rattled-atoms')
sc.add_structure(atoms4, compute_fit_matrix=False)

# fitting
opt = Optimizer(sc.get_fit_data())
opt.train()

fcp = ForceConstantPotential(cs, opt.parameters)
fcs = fcp.get_force_constants(atoms)

# printing
sc.print_cluster_space()
sc.print_cluster_space(True)
