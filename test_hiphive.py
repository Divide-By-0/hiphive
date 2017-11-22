from ase.build import bulk
from ase.calculators.emt import EMT
from hiphive import ClusterSpace, StructureContainer, ForceConstantPotential
from hiphive.fitting import Optimizer

# Parameters
cutoffs = [4.0, 4.0]

# Setup supercells
atoms = bulk('Al', cubic=True).repeat(3)
calc = EMT()

atoms2 = atoms.copy()
atoms2.set_calculator(calc)
atoms2.rattle(0.03)
atoms2.new_array('forces', atoms2.get_forces())
atoms2.new_array('displacements', atoms2.positions - atoms.get_positions())
atoms2.positions = atoms.get_positions()
atoms2.calc = None


# Setup HiPhive
cs = ClusterSpace(atoms, cutoffs)
sc = StructureContainer(cs)
sc.add_structure(atoms2, user_tag='atoms2')
sc.add_structure(atoms2, user_tag='rattled-atoms')
sc.add_structure(atoms2, compute_fit_matrix=False)

# fitting
opt = Optimizer(sc.get_fit_data())
opt.train()

fcp = ForceConstantPotential(cs, opt.parameters)
fcs = fcp.get_force_constants(atoms)

# printing
sc.print_structures()
cs.print_orbits()
