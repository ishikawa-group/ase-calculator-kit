"""Batch helpers and batched D3 against real torch-sim, on the CPU.

Skipped where torch-sim (the ``batch`` extra) is not installed, as in CI. No
weights are downloaded: the helpers are exercised on torch-sim's own
Lennard-Jones model wrapped in the kit's ``KitBatchModel``, and the D3 term is
compared with the torch-dftd ASE calculator the non-batch path uses.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule
from ase.constraints import FixAtoms, FixBondLength

torch = pytest.importorskip("torch")
ts = pytest.importorskip("torch_sim")

from ase_calculator_kit import (  # noqa: E402
    batch_md,
    batch_relax,
    batch_singlepoint,
    to_batch_state,
)
from ase_calculator_kit._torchsim import KitBatchModel, TorchDFTD3BatchModel  # noqa: E402


def _lj_model(*, requires_charge_spin=False, d3=None):
    from torch_sim.models.lennard_jones import LennardJonesModel

    base = LennardJonesModel(
        sigma=2.3, epsilon=0.05, cutoff=6.0, device=torch.device("cpu"),
        dtype=torch.float64, compute_stress=True,
    )
    extras = {"charge": "charge", "spin": "spin"} if requires_charge_spin else None
    return KitBatchModel(
        base, settings={"backend": "lj"}, d3=d3,
        requires_charge_spin=requires_charge_spin, extras=extras,
    )


def _slab():
    slab = fcc111("Cu", (2, 2, 3), vacuum=6.0, a=3.6)
    slab.set_constraint(FixAtoms(indices=[a.index for a in slab if a.tag == 3]))
    slab.rattle(0.05, seed=1)
    slab.info["label"] = "slab"
    return slab


def _cluster():
    atoms = Atoms("Ar4", positions=[[0, 0, 0], [2.7, 0, 0], [0, 2.6, 0], [0, 0, 2.8]])
    atoms.rattle(0.05, seed=2)
    return atoms


def _bulk():
    atoms = bulk("Ar", "fcc", a=5.3).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=3)
    return atoms


def test_singlepoint_matches_direct_model_calls_and_keeps_order():
    model = _lj_model()
    inputs = [_slab(), _cluster(), _bulk()]  # pbc groups: TTF, FFF, TTT

    results = batch_singlepoint(inputs, model)

    assert [len(a) for a in results] == [len(a) for a in inputs]
    for source, result in zip(inputs, results):
        state = to_batch_state([source], model)
        direct = model(state)
        assert result.get_potential_energy() == pytest.approx(float(direct["energy"][0]))
        np.testing.assert_allclose(
            result.get_forces(apply_constraint=False), direct["forces"].numpy(), atol=1e-12
        )
        assert result is not source
        assert result.info == source.info
        assert len(result.constraints) == len(source.constraints)
    assert "stress" not in results[1].calc.results  # no periodic axis
    assert results[2].get_stress().shape == (6,)


def test_relax_honours_fixatoms_and_fmax():
    model = _lj_model()
    slab = _slab()
    fixed = slab.constraints[0].get_indices()

    relaxed, cluster = batch_relax([slab, _cluster()], model, fmax=0.01, max_steps=2000)

    np.testing.assert_allclose(relaxed.positions[fixed], slab.positions[fixed], atol=1e-12)
    assert relaxed.info["converged"] and cluster.info["converged"]
    assert np.linalg.norm(relaxed.get_forces(), axis=1).max() < 0.01
    assert np.linalg.norm(cluster.get_forces(), axis=1).max() < 0.01
    assert relaxed.info["label"] == "slab"


def test_relax_reports_nonconvergence():
    model = _lj_model()
    (result,) = batch_relax([_cluster()], model, fmax=1e-6, max_steps=5)
    assert result.info["converged"] is False


def test_relax_cell_needs_full_pbc():
    with pytest.raises(ValueError, match="fully periodic"):
        batch_relax([_slab()], _lj_model(), relax_cell=True)


def test_unsupported_ase_constraints_are_refused_not_dropped():
    atoms = _cluster()
    atoms.set_constraint(FixBondLength(0, 1))
    with pytest.raises(ValueError, match="FixBondLength"):
        batch_singlepoint([atoms], _lj_model())


def test_mixed_pbc_needs_grouping_in_to_batch_state():
    with pytest.raises(ValueError, match="share pbc"):
        to_batch_state([_slab(), _cluster()], _lj_model())


def test_md_moves_free_atoms_only_and_sets_momenta():
    model = _lj_model()
    slab = _slab()
    fixed = slab.constraints[0].get_indices()

    (final,) = batch_md([slab], model, temperature_K=300, steps=20, timestep_fs=2.0, seed=3)

    np.testing.assert_allclose(final.positions[fixed], slab.positions[fixed], atol=1e-12)
    assert np.abs(final.positions - slab.positions).max() > 1e-4
    assert final.get_kinetic_energy() > 0
    np.testing.assert_allclose(final.get_momenta()[fixed], 0.0, atol=1e-12)


def test_molecular_model_refuses_a_state_without_charge_and_spin():
    model = _lj_model(requires_charge_spin=True)
    state = ts.initialize_state([_cluster()], model.device, model.dtype)
    with pytest.raises(ValueError, match="charge and spin"):
        model(state)


def test_to_batch_state_reads_and_checks_charge_and_multiplicity():
    model = _lj_model(requires_charge_spin=True)
    water = molecule("H2O")
    water.info.update(charge=0, spin=1)
    hydroxyl = molecule("OH")
    hydroxyl.info.update(charge=-1, spin=1)

    state = to_batch_state([water, hydroxyl], model)
    assert state.charge.tolist() == [0.0, -1.0]
    assert state.spin.tolist() == [1.0, 1.0]
    model(state)  # passes the guard

    radical = molecule("OH")
    radical.info.update(charge=0, spin=1)  # 9 electrons cannot be a singlet
    with pytest.raises(ValueError, match="Structure 1"):
        to_batch_state([water, radical], model)

    missing = molecule("H2O")
    with pytest.raises(ValueError, match="Structure 0"):
        to_batch_state([missing], model)


def test_guard_checks_electron_parity_on_the_state():
    model = _lj_model(requires_charge_spin=True)
    hydroxyl = molecule("OH")
    hydroxyl.info.update(charge=0, spin=2)
    state = to_batch_state([hydroxyl], model)
    state.spin = torch.tensor([1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="inconsistent"):
        model(state)


# --- batched D3 against the ASE path -----------------------------------------


def _d3_systems():
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    cu.rattle(0.05, seed=1)
    slab = fcc111("Pt", (2, 2, 3), vacuum=7.0)
    slab += molecule("CO", positions=[[0, 0, 0], [0, 0, 1.15]])
    slab.positions[-2:] += slab.positions[8] + [0, 0, 1.9]
    slab.rattle(0.03, seed=2)
    water = molecule("H2O")
    benzene = molecule("C6H6")
    benzene.positions += [0, 0, 3.5]
    return [[cu], [slab], [water, water + benzene]]


@pytest.mark.parametrize("damping", ["bj", "zero"])
def test_batched_d3_matches_the_ase_calculator(damping):
    pytest.importorskip("torch_dftd")
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

    for group in _d3_systems():
        state = ts.io.atoms_to_state(group, torch.device("cpu"), torch.float64)
        d3 = TorchDFTD3BatchModel(
            xc="pbe", device="cpu", dtype=torch.float64, damping=damping,
            cutoff=14.0, cutoff_smoothing="poly",
        )
        out = d3(state)
        start = 0
        for k, atoms in enumerate(group):
            ref = atoms.copy()
            ref.calc = TorchDFTD3Calculator(
                damping=damping, xc="pbe", device="cpu", cutoff=14.0,
                cutoff_smoothing="poly",
            )
            n = len(atoms)
            assert float(out["energy"][k]) == pytest.approx(ref.get_potential_energy(), abs=1e-6)
            np.testing.assert_allclose(
                out["forces"][start:start + n].numpy(), ref.get_forces(), atol=1e-5
            )
            if atoms.pbc.any():
                np.testing.assert_allclose(
                    out["stress"][k].numpy(), ref.get_stress(voigt=False), atol=1e-5
                )
            start += n


def test_d3_is_added_to_the_base_model():
    pytest.importorskip("torch_dftd")
    d3 = TorchDFTD3BatchModel(xc="pbe", device="cpu", dtype=torch.float64)
    plain, with_d3 = _lj_model(), _lj_model(d3=d3)
    state = to_batch_state([_bulk()], plain)

    base, total, extra = plain(state), with_d3(state), d3(state)

    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(total[key], base[key] + extra[key])


def test_placeholder_box_for_models_that_need_a_cell():
    """MACE-POLAR needs a finite cell even with pbc=False; atoms must not move."""
    from torch_sim.models.lennard_jones import LennardJonesModel

    base = LennardJonesModel(sigma=2.3, epsilon=0.05, cutoff=6.0, dtype=torch.float64)
    model = KitBatchModel(base, settings={}, molecule_cell_padding=20.0)
    cluster = _cluster()

    state = to_batch_state([cluster], model)
    np.testing.assert_allclose(state.positions.numpy(), cluster.positions)
    assert abs(torch.linalg.det(state.row_vector_cell[0]).item()) > 20.0**3

    (result,) = batch_singlepoint([cluster], model)
    assert result.cell.volume == 0.0
    plain = batch_singlepoint([cluster], _lj_model())[0]
    assert result.get_potential_energy() == pytest.approx(plain.get_potential_energy())


def _count_calls(model) -> list:
    calls: list = []
    original = model.base.forward

    def counted(state, **kwargs):
        calls.append(state.n_systems)
        return original(state, **kwargs)

    model.base.forward = counted
    return calls


def test_refused_structures_fail_before_any_group_is_computed():
    """The bulk group comes first; a refusal in the molecule group must not wait for it."""
    model = _lj_model()
    model.nonperiodic_error = "no molecules here"
    calls = _count_calls(model)
    inputs = [_bulk(), _cluster()]

    with pytest.raises(ValueError, match="Structure 1: no molecules here"):
        batch_singlepoint(inputs, model, autobatcher=False)
    with pytest.raises(ValueError, match="Structure 1: no molecules here"):
        batch_relax(inputs, model, autobatcher=False)
    with pytest.raises(ValueError, match="Structure 1: no molecules here"):
        batch_md(inputs, model, temperature_K=300, steps=2, autobatcher=False)
    assert calls == []

    with pytest.raises(ValueError, match="no molecules here"):
        to_batch_state([_cluster()], model)
    with pytest.raises(ValueError, match="no molecules here"):
        model(to_batch_state([_cluster()], _lj_model()))  # direct torch-sim use

    (result,) = batch_singlepoint([_bulk()], model, autobatcher=False)
    assert np.isfinite(result.get_potential_energy())


def test_bad_charge_in_a_later_group_fails_before_computing():
    model = _lj_model(requires_charge_spin=True)
    calls = _count_calls(model)
    bulk_ok = _bulk()
    bulk_ok.info.update(charge=0, spin=1)
    cluster = _cluster()
    cluster.info.update(charge=0, spin=2)  # Ar4 has an even electron count

    with pytest.raises(ValueError, match="Structure 1"):
        batch_singlepoint([bulk_ok, cluster], model, autobatcher=False)
    assert calls == []


def test_non_finite_forces_are_kept_not_dropped():
    model = _lj_model()
    original = model.base.forward

    def nan_forces(state, **kwargs):
        out = dict(original(state, **kwargs))
        out["forces"] = torch.full_like(out["forces"], float("nan"))
        return out

    model.base.forward = nan_forces
    (result,) = batch_singlepoint([_bulk()], model, autobatcher=False)

    assert np.isnan(result.get_forces()).all()
    assert np.isfinite(result.get_potential_energy())


def test_gpu_memory_is_measured_once_per_pbc_and_size_range(monkeypatch):
    """torch-sim's OOM probe takes tens of seconds; repeat calls must reuse it."""
    import torch_sim.autobatching as autobatching

    calls = []

    def fake_probe(state, model, **kwargs):
        calls.append(state.n_atoms)
        return 64

    monkeypatch.setattr(autobatching, "determine_max_batch_size", fake_probe)
    model = _lj_model()
    small = [_bulk(), _bulk()]

    batch_singlepoint(small, model, autobatcher=True)
    measured = len(calls)
    assert measured > 0
    batch_relax(small, model, autobatcher=True, max_steps=3)
    batch_md(small, model, autobatcher=True, temperature_K=100, steps=2, seed=0)
    assert len(calls) == measured  # same pbc and sizes: reused, not re-probed

    batch_singlepoint([_cluster()], model, autobatcher=True)  # other pbc
    assert len(calls) > measured
    measured = len(calls)

    big = _bulk().repeat((2, 1, 1))  # twice the metric: outside the band
    batch_singlepoint([big], model, autobatcher=True)
    assert len(calls) > measured


def test_memory_probe_is_capped_at_the_input_and_widened_when_needed(monkeypatch):
    """A probe to 500 000 atoms took 18 minutes for five UMA structures."""
    import torch_sim.autobatching as autobatching

    caps: list[int] = []
    oom_at: dict = {"batches": None}

    def fake_probe(state, model, max_atoms, **kwargs):
        caps.append(max_atoms)
        reachable = max(1, max_atoms // state.n_atoms)  # no OOM before the cap
        return min(reachable, oom_at["batches"] or reachable)

    monkeypatch.setattr(autobatching, "determine_max_batch_size", fake_probe)
    model = _lj_model()
    unit = _bulk()  # 8 atoms

    batch_singlepoint([unit.copy() for _ in range(2)], model, autobatcher=True)
    assert set(caps) == {1000}  # 4 x 16 atoms, raised to the floor
    probes = len(caps)

    batch_singlepoint([unit.copy() for _ in range(2)], model, autobatcher=True)
    assert len(caps) == probes  # fits under the measured floor

    many = [unit.copy() for _ in range(200)]  # 1600 atoms, more than the floor covers
    batch_singlepoint(many, model, autobatcher=True)
    assert set(caps[probes:]) == {4 * 1600}  # measured again, wider
    probes = len(caps)
    batch_singlepoint(many, model, autobatcher=True)
    assert len(caps) == probes

    oom_at["batches"] = 10  # the GPU fills up before the cap
    huge = [unit.copy() for _ in range(1000)]
    batch_singlepoint(huge, model, autobatcher=True)
    probes = len(caps)
    batch_singlepoint(huge, model, autobatcher=True)
    assert len(caps) == probes  # a wider probe would not be wider: reused


def test_relaxed_structures_reuse_the_memory_measurement(monkeypatch):
    """A slab's metric follows its bounding box, which relaxation changes."""
    import torch_sim.autobatching as autobatching

    calls = []
    monkeypatch.setattr(
        autobatching, "determine_max_batch_size",
        lambda state, model, **kwargs: calls.append(state.n_atoms) or 64,
    )
    model = _lj_model()
    inputs = [_slab(), _slab()]
    inputs[1].rattle(0.2, seed=7)

    relaxed = batch_relax(inputs, model, autobatcher=True, fmax=0.05, max_steps=200)
    measured = len(calls)
    batch_singlepoint(relaxed, model, autobatcher=True)
    assert len(calls) == measured


def test_optimizer_settings_reach_init_and_step():
    """ts.optimize gives **kwargs to the step only; init settings must not raise."""
    from ase_calculator_kit.batch import _split_optimizer_kwargs

    init, step = _split_optimizer_kwargs(
        ts, ts.Optimizer.fire, {"dt_start": 0.05, "dt_max": 0.5, "fire_flavor": "vv_fire"}
    )
    assert init == {"dt_start": 0.05, "fire_flavor": "vv_fire"}
    assert step == {"dt_max": 0.5, "fire_flavor": "vv_fire"}

    init, step = _split_optimizer_kwargs(ts, ts.Optimizer.bfgs, {"max_step": 0.1})
    assert init == {"max_step": 0.1} and step == {}
    init, step = _split_optimizer_kwargs(ts, ts.Optimizer.lbfgs, {"max_step": 0.1})
    assert init == {} and step == {"max_step": 0.1}

    with pytest.raises(TypeError, match="'maxstep'.*max_step"):
        _split_optimizer_kwargs(ts, ts.Optimizer.bfgs, {"maxstep": 0.1})


@pytest.mark.parametrize(
    ("optimizer", "settings"),
    [
        ("fire", {"dt_start": 0.05, "dt_max": 0.5}),
        ("lbfgs", {"max_history": 10, "max_step": 0.1}),
        ("bfgs", {"max_step": 0.1, "alpha": 50.0}),
        ("gradient_descent", {}),
    ],
)
def test_every_optimizer_relaxes_and_honours_fixatoms(optimizer, settings):
    model = _lj_model()
    slab = _slab()
    fixed = slab.constraints[0].get_indices()

    relaxed, cluster = batch_relax(
        [slab, _cluster()], model, optimizer=optimizer, fmax=0.01, max_steps=3000, **settings
    )

    np.testing.assert_allclose(relaxed.positions[fixed], slab.positions[fixed], atol=1e-12)
    assert relaxed.info["converged"] and cluster.info["converged"]
    assert np.linalg.norm(relaxed.get_forces(), axis=1).max() < 0.01
