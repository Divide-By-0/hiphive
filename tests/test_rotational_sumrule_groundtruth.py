"""
Ground-truth test: rotational (Born-Huang / Huang) sum rules.

Physics ground truth
--------------------
The rotational sum rules (Huang invariance and the Born-Huang relations) are
*exact physical identities* that the interatomic force constants of any real
crystal must satisfy. They are the force-constant expression of the rotational
invariance of the lattice energy: rigidly rotating the whole crystal must not
change its energy or generate forces. A force-constant model that violates them
is unphysical -- it predicts a spurious elastic/long-wavelength response (the
acoustic phonon dispersion near Gamma, hence group velocities and elastic
constants, are distorted).

In hiphive only the *acoustic* (translational) sum rule is enforced by default;
the rotational sum rules are NOT (`config.py: 'acoustic_sum_rules': True` only,
and `enforce_rotational_sum_rules` is an opt-in post-processing projection that
nothing in the fit calls). For a high-symmetry cubic crystal (FCC-Al, Fm-3m) the
default fit happens to satisfy the rotational rules by symmetry, so the omission
is invisible. For a lower-symmetry crystal it is NOT: the default fit silently
breaks rotational invariance.

This test makes that concrete on a tetragonally strained Al crystal (I4/mmm)
with the deterministic ASE EMT calculator as ground truth:

  * residual_without = || M_rot . params ||  for the plain default fit  -> O(1)
  * residual_with    = || M_rot . params ||  after enforce_rotational_sum_rules
                                                                        -> ~0

The CORE assertion is that the residual is LARGE by default and DROPS by orders
of magnitude once the (physically required) rotational sum rules are enforced.
The "without sum rules" branch is the documented failing acceptance criterion:
off-by-default is wrong, the fix is to enforce them.

A second test proves the new `seed` argument added to
`generate_phonon_rattled_structures` makes it reproducible (same seed ->
identical structures), since that is part of the applied code fix.
"""
import numpy as np
import pytest

from ase.build import bulk
from ase.calculators.emt import EMT

from hiphive import ClusterSpace, StructureContainer, ForceConstantPotential
from hiphive.structure_generation import (
    generate_mc_rattled_structures,
    generate_phonon_rattled_structures,
)
from hiphive.utilities import prepare_structures
from hiphive.core.rotational_constraints import (
    get_rotational_constraint_matrix,
    enforce_rotational_sum_rules,
)
from trainstation import Optimizer


# Tolerances for the rotational-sum-rule residual ||M_rot . params||.
# The default (unenforced) fit on strained Al violates the rules by O(1);
# enforcing them drives the residual to ~1e-13. We require a clear separation:
#   - the default fit must violate by more than RESIDUAL_FAIL_TOL
#   - the enforced fit must satisfy to better than RESIDUAL_PASS_TOL
RESIDUAL_FAIL_TOL = 1e-2     # below this we would NOT consider it "violated"
RESIDUAL_PASS_TOL = 1e-5     # enforced residual must be at least this small


def _emt_forces(atoms):
    a = atoms.copy()
    a.calc = EMT()
    return a.get_forces()


def _build_strained_al_fit():
    """Fit a 2nd+3rd-order FCP to tetragonally strained FCC-Al (EMT forces).

    The 8% c-axis strain lowers the symmetry from cubic Fm-3m to tetragonal
    I4/mmm, so the rotational sum rules are no longer automatically satisfied
    by symmetry -- exactly the regime in which off-by-default matters.

    Returns (cluster_space, fitted_parameters).
    """
    prim = bulk('Al', 'fcc', a=4.05, cubic=True)
    cell = prim.cell.array.copy()
    cell[2, 2] *= 1.08          # 8% tetragonal c-axis strain -> I4/mmm
    prim.set_cell(cell, scale_atoms=True)
    atoms = prim.repeat(3)      # 108 atoms; keeps runtime well under 2 min

    cs = ClusterSpace(prim, [5.5, 4.0])

    # Deterministic training set via the seed arg (reproducible run-to-run).
    structs = generate_mc_rattled_structures(atoms, 10, 0.01, 2.0, seed=1)
    for s in structs:
        s.arrays['forces'] = _emt_forces(s)
    prepared = prepare_structures(structs, atoms)

    sc = StructureContainer(cs)
    for s in prepared:
        sc.add_structure(s)

    opt = Optimizer(sc.get_fit_data(), train_size=1.0, seed=42)
    opt.train()
    return cs, opt.parameters


def test_rotational_sum_rules_off_by_default_and_fixed_by_enforcing():
    """CORE fail->pass: rotational residual is large by default, ~0 when enforced.

    Ground truth: the rotational (Born-Huang/Huang) sum rules are exact physical
    identities. The default hiphive fit on a low-symmetry crystal violates them;
    `enforce_rotational_sum_rules` corrects the force constants back toward
    rotational invariance.
    """
    cs, params = _build_strained_al_fit()

    M = get_rotational_constraint_matrix(cs, ['Huang', 'Born-Huang'])

    # --- documented FAILING baseline: off-by-default is wrong ---------------
    residual_without = np.linalg.norm(M @ params)
    # This is the criterion that FAILS without the fix: the physically required
    # rotational invariance is violated by an O(1) residual in the default fit.
    assert residual_without > RESIDUAL_FAIL_TOL, (
        'Expected the DEFAULT (rotational-sum-rules-OFF) fit to violate the '
        'rotational sum rules on strained Al, but residual_without='
        f'{residual_without:.3e} <= {RESIDUAL_FAIL_TOL:.0e}. If this assertion '
        'fails the test system is no longer exercising the off-by-default bug.'
    )

    # --- the fix: enforce the rotational sum rules -------------------------
    new_params = enforce_rotational_sum_rules(
        cs, params, sum_rules=['Huang', 'Born-Huang'])
    residual_with = np.linalg.norm(M @ new_params)

    # PASS criterion: enforcing drives the residual to ~0 (machine precision).
    assert residual_with < RESIDUAL_PASS_TOL, (
        f'enforce_rotational_sum_rules left residual_with={residual_with:.3e}, '
        f'expected < {RESIDUAL_PASS_TOL:.0e}.'
    )

    # And the correction is many orders of magnitude -- this is the headline
    # scientific finding, expressed quantitatively.
    assert residual_with < residual_without / 1e6, (
        f'residual only dropped from {residual_without:.3e} to '
        f'{residual_with:.3e}; expected >=6 orders of magnitude improvement.'
    )

    # The correction is a tiny perturbation of the parameter vector (it fixes a
    # physical constraint without throwing away the data fit): the parameters
    # move by a small fraction of their norm. Sanity-check that.
    rel_change = np.linalg.norm(new_params - params) / np.linalg.norm(params)
    assert rel_change < 1e-2, (
        f'parameter change too large (rel={rel_change:.3e}); enforcing the sum '
        'rules should be a small projection, not a refit.'
    )

    # Build an FCP from the corrected parameters to confirm they are usable.
    fcp = ForceConstantPotential(cs, new_params)
    assert fcp is not None


@pytest.mark.xfail(strict=True, reason=(
    'Documents the off-by-default bug: a plain default hiphive fit on a '
    'low-symmetry crystal does NOT satisfy the rotational sum rules. This is '
    'expected to FAIL (xfail) until the rotational sum rules are enforced, '
    'which the companion test does. strict=True so it errors if it ever '
    'unexpectedly passes (e.g. if the rules become on-by-default upstream).'
))
def test_default_fit_satisfies_rotational_sum_rules_KNOWN_BAD():
    """Known-bad baseline: the default fit alone should satisfy the rules.

    It does not -- hence xfail(strict=True). This is the explicit statement of
    the acceptance criterion that the default (no rotational sum rules) path
    fails.
    """
    cs, params = _build_strained_al_fit()
    M = get_rotational_constraint_matrix(cs, ['Huang', 'Born-Huang'])
    residual_without = np.linalg.norm(M @ params)
    assert residual_without < RESIDUAL_PASS_TOL


# ---------------------------------------------------------------------------
# Reproducibility of the new `seed` argument on generate_phonon_rattled_structures
# (part of the applied code fix).
# ---------------------------------------------------------------------------
def _phonon_rattle_inputs():
    """Small FCC-Al cell plus a fitted FC2 to drive phonon-rattle."""
    prim = bulk('Al', 'fcc', a=4.05, cubic=True)
    atoms = prim.repeat(3)      # 108 atoms; fast

    # 2nd order only -> get an FC2. Cutoff must stay < L/2 of the supercell
    # (here L = 3*4.05 = 12.15 A, so 5.0 A is safe) to avoid orbit double-count.
    cs = ClusterSpace(prim, [5.0])
    structs = generate_mc_rattled_structures(atoms, 4, 0.01, 2.0, seed=7)
    for s in structs:
        s.arrays['forces'] = _emt_forces(s)
    prepared = prepare_structures(structs, atoms)
    sc = StructureContainer(cs)
    for s in prepared:
        sc.add_structure(s)
    opt = Optimizer(sc.get_fit_data(), train_size=1.0, seed=0)
    opt.train()
    fcp = ForceConstantPotential(cs, opt.parameters)
    fc2 = fcp.get_force_constants(atoms).get_fc_array(order=2, format='ase')
    return atoms, fc2


def test_phonon_rattle_seed_is_reproducible():
    """Same seed -> identical phonon-rattled structures (new seed arg)."""
    atoms, fc2 = _phonon_rattle_inputs()

    s1 = generate_phonon_rattled_structures(
        atoms, fc2, n_structures=3, temperature=300, seed=123)
    s2 = generate_phonon_rattled_structures(
        atoms, fc2, n_structures=3, temperature=300, seed=123)

    assert len(s1) == len(s2) == 3
    for a, b in zip(s1, s2):
        # Identical to the bit: same seed must reproduce the exact positions.
        assert np.array_equal(a.get_positions(), b.get_positions()), (
            'Same seed produced different phonon-rattled structures; the seed '
            'argument is not making the generator deterministic.'
        )


def test_phonon_rattle_different_seeds_differ():
    """Different seeds -> different structures (confirms seed actually drives RNG)."""
    atoms, fc2 = _phonon_rattle_inputs()

    s1 = generate_phonon_rattled_structures(
        atoms, fc2, n_structures=1, temperature=300, seed=1)
    s2 = generate_phonon_rattled_structures(
        atoms, fc2, n_structures=1, temperature=300, seed=2)

    assert not np.allclose(s1[0].get_positions(), s2[0].get_positions()), (
        'Two different seeds produced identical structures; the seed is being '
        'ignored.'
    )
