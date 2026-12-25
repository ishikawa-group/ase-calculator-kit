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
from ase_calculator_kit import batch as batch_module  # noqa: E402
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
        assert result.info.keys() == source.info.keys()  # ASE 3.30 keeps arrays in there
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


def test_relax_never_reports_nan_positions_as_converged(monkeypatch):
    """MatterSim gave NaN positions with zero forces, which pass the force test."""
    optimize = ts.optimize

    def broken(*args, **kwargs):
        final = optimize(*args, **kwargs)
        final.positions[final.system_idx == 0] = float("nan")
        final.forces[final.system_idx == 0] = 0.0
        return final

    monkeypatch.setattr(ts, "optimize", broken)
    bad, good = batch_relax([_cluster(), _cluster()], _lj_model(), fmax=0.01, max_steps=2000)
    assert np.isnan(bad.positions).all() and bad.info["converged"] is False
    assert np.isfinite(good.positions).all() and good.info["converged"] is True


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


class _FakeGPU:
    """Stands in for the GPU memory: every structure of a batch holds ``bytes_per`` bytes.

    ``calls`` lists the size of every batch whose memory was read. The first
    read holds ``first_extra`` more, like the first call of a real model.
    The model itself still runs.
    """

    def __init__(self, monkeypatch, *, bytes_per=1.0, free=1e12, oom_at=None, first_extra=0.0):
        self.calls: list[int] = []
        self.bytes_per = bytes_per
        self.first_extra = first_extra
        self.oom_at = oom_at
        self.free = free  # change it to fill or empty the fake GPU between calls
        monkeypatch.setattr(batch_module, "_call", self.call)
        monkeypatch.setattr(batch_module, "_free_memory", lambda device: self.free)

    def call(self, model, state):
        n = state.n_systems
        self.calls.append(n)
        if self.oom_at is not None and n >= self.oom_at:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        extra = self.first_extra if len(self.calls) == 1 else 0.0
        return model(state), self.bytes_per * n + extra


def _copies(atoms, count, *, rattle=False):
    out = [atoms.copy() for _ in range(count)]
    if rattle:
        for k, item in enumerate(out):
            item.rattle(0.02, seed=10 + k)
    return out


def test_singlepoint_measures_the_batch_size_on_the_input_itself(monkeypatch):
    gpu = _FakeGPU(monkeypatch, bytes_per=100.0, free=4000.0)  # cap 2800: 16 fits, 32 not
    model = _lj_model()
    inputs = _copies(_bulk(), 80, rattle=True)

    calls = _count_calls(model)
    results = batch_singlepoint(inputs, model, autobatcher=True)

    assert gpu.calls == [1, 2, 4, 8, 16]
    # One run first without reading its memory, then the largest that fitted for the other 48.
    assert calls == [1, 1, 2, 4, 8, 16, 16, 16, 16]
    assert sum(calls) == len(inputs)  # nothing computed twice
    reference = batch_singlepoint(inputs, _lj_model(), autobatcher=False)
    for got, want in zip(results, reference):
        assert got.get_potential_energy() == pytest.approx(want.get_potential_energy(), abs=1e-12)
        np.testing.assert_allclose(got.get_forces(), want.get_forces(), atol=1e-12)
        np.testing.assert_allclose(got.get_stress(), want.get_stress(), atol=1e-12)

    calls.clear()
    batch_singlepoint(inputs, model, autobatcher=True)
    assert calls == [16] * 5 and gpu.calls == [1, 2, 4, 8, 16]  # the plan is reused


@pytest.mark.parametrize(
    ("n", "free", "sizes", "chosen", "stop"),
    [
        (300, 4000.0, [1, 1, 2, 4, 8, 16], 16, "next size over the memory cap"),
        (300, 1e6, [1, 1, 2, 4, 8, 16, 32, 64, 128, 256, 300], 300, "input"),  # everything fits
        (5, 1e6, [1, 1, 2, 4, 5], 5, "input"),
        (300, 100.0, [1, 1], 1, "over the memory cap"),  # one structure always runs
    ],
)
def test_relax_and_md_take_the_largest_batch_that_fits(monkeypatch, n, free, sizes, chosen, stop):
    """Memory alone decides: in 0.7.0 a slow timing could end the search at one structure.

    The first call holds 2000 bytes more, over half the 2800 cap of the first
    case: read as one structure's memory, it would end that search at one.
    """
    gpu = _FakeGPU(monkeypatch, bytes_per=100.0, free=free, first_extra=2000.0)
    model = _lj_model()
    limit, metrics = batch_module._batch_limit(model, _copies(_bulk(), n), True, 0.7)
    assert gpu.calls == sizes
    assert limit == pytest.approx(chosen * metrics[0], rel=1e-3)
    (plan,) = model._kit_batch_plans.values()
    assert plan["stop"] == stop

    assert batch_module._batch_limit(model, _copies(_bulk(), n), True, 0.7)[0] == limit
    assert gpu.calls == sizes  # the plan is reused


def test_a_plan_serves_every_helper_and_is_kept_per_pbc_size_and_cap(monkeypatch):
    gpu = _FakeGPU(monkeypatch, bytes_per=100.0, free=4000.0)
    model = _lj_model()
    inputs = _copies(_bulk(), 80)

    batch_singlepoint(inputs, model, autobatcher=True)
    measured = len(gpu.calls)
    batch_relax(inputs, model, autobatcher=True, max_steps=3)
    batch_md(inputs, model, autobatcher=True, temperature_K=100, steps=2, seed=0)
    assert len(gpu.calls) == measured  # same pbc and sizes: reused

    batch_singlepoint(_copies(_cluster(), 80), model, autobatcher=True)  # other pbc
    assert len(gpu.calls) > measured
    measured = len(gpu.calls)

    big = _bulk().repeat((2, 1, 1))  # twice the metric: outside the band
    batch_singlepoint(_copies(big, 80), model, autobatcher=True)
    assert len(gpu.calls) > measured
    measured = len(gpu.calls)

    batch_singlepoint(_copies(big, 80), model, autobatcher=True, max_memory_fraction=0.5)
    assert len(gpu.calls) > measured  # another memory cap is another plan


def test_single_structures_and_the_cpu_skip_the_measurement(monkeypatch):
    gpu = _FakeGPU(monkeypatch)
    model = _lj_model()
    batch_singlepoint([_bulk()], model, autobatcher=True)
    batch_singlepoint(_copies(_bulk(), 5), model)  # "auto" on the CPU: one batch
    assert gpu.calls == []


def test_a_short_remainder_runs_as_one_batch(monkeypatch):
    """Three are left when size 4 is next: they run together."""
    gpu = _FakeGPU(monkeypatch)
    model = _lj_model()
    calls = _count_calls(model)
    batch_singlepoint(_copies(_bulk(), 7), model, autobatcher=True)
    assert calls == [1, 1, 2, 3]
    assert gpu.calls == [1, 2, 3]  # the first call's memory is not read


def test_the_memory_cap_bounds_the_batch(monkeypatch):
    inputs = _copies(_bulk(), 40)

    model = _lj_model()
    gpu = _FakeGPU(monkeypatch, bytes_per=100.0, free=1000.0)  # 70 % -> 700 bytes
    calls = _count_calls(model)
    batch_singlepoint(inputs, model, autobatcher=True)
    assert gpu.calls == [1, 2, 4]  # 8 would need 800 bytes
    assert max(calls) == 4 and sum(calls) == 40
    assert model._kit_batch_plans[((True, True, True), 0.7)]["stop"] == "next size over the memory cap"

    model = _lj_model()
    gpu = _FakeGPU(monkeypatch, bytes_per=100.0, free=1000.0)
    calls = _count_calls(model)
    batch_singlepoint(inputs, model, autobatcher=True, max_memory_fraction=0.3)
    assert gpu.calls == [1, 2]
    assert max(calls) == 2


@pytest.mark.parametrize("n", [2, 3, 5, 12, 20, 100, 256])
def test_repeated_inputs_settle_without_measuring_again(monkeypatch, n):
    """Every input that fits settles into one batch, with no measuring left."""
    gpu = _FakeGPU(monkeypatch)
    model = _lj_model()
    calls = _count_calls(model)
    inputs = _copies(_bulk(), n)
    partitions, measured = [], []
    for _ in range(5):
        before, read = len(calls), len(gpu.calls)
        batch_singlepoint(inputs, model, autobatcher=True)
        partitions.append(calls[before:])
        measured.append(gpu.calls[read:])
    assert all(sum(p) == n for p in partitions)
    assert partitions[2] == partitions[3] == partitions[4] == [n]
    assert measured[3] == measured[4] == []


def test_a_remainder_that_does_not_fit_runs_at_the_current_size(monkeypatch):
    """Three left would take 300 bytes, over the 280 cap; two take 200."""
    gpu = _FakeGPU(monkeypatch, bytes_per=100.0, free=400.0)
    model = _lj_model()
    calls = _count_calls(model)
    batch_singlepoint(_copies(_bulk(), 7), model, autobatcher=True)
    assert gpu.calls == [1, 2]
    assert calls == [1, 1, 2, 2, 1]


def test_reused_plans_follow_the_memory_free_now(monkeypatch):
    """Another model filling the GPU shrinks the batch; freeing it restores the size."""
    gpu = _FakeGPU(monkeypatch, bytes_per=100.0, free=5000.0)  # cap 3500: 32 fits, 64 not
    model = _lj_model()
    inputs = _copies(_bulk(), 200)
    calls = _count_calls(model)
    batch_singlepoint(inputs, model, autobatcher=True)
    plan = model._kit_batch_plans[((True, True, True), 0.7)]
    assert plan["stop"] == "next size over the memory cap" and max(calls) == 32
    metric = float(batch_module._memory_metrics(inputs[:1], model)[0])

    gpu.free = 2000.0  # cap 1400: only the sizes measured at 8 or below fit
    gpu.calls.clear()
    calls.clear()
    batch_singlepoint(inputs, model, autobatcher=True)
    assert gpu.calls == [] and max(calls) == 8 and sum(calls) == 200
    limit, _ = batch_module._batch_limit(model, inputs, True, 0.7)  # relax and MD use it too
    assert limit == pytest.approx(8 * metric, rel=1e-3)

    gpu.free = 5000.0
    calls.clear()
    batch_singlepoint(inputs, model, autobatcher=True)
    assert gpu.calls == [] and max(calls) == 32
    assert batch_module._batch_limit(model, inputs, True, 0.7)[0] == pytest.approx(32 * metric, rel=1e-3)


def test_carrying_on_checks_the_cap_before_the_next_size(monkeypatch):
    """A search that ran out of input at 28 resumes at 56, which no longer fits."""
    gpu = _FakeGPU(monkeypatch, bytes_per=100.0, free=1e6)
    model = _lj_model()
    inputs = _copies(_bulk(), 60)
    batch_singlepoint(inputs, model, autobatcher=True)
    assert gpu.calls == [1, 2, 4, 8, 16, 28]
    assert model._kit_batch_plans[((True, True, True), 0.7)]["stop"] == "input"

    gpu.free = 3900.0  # cap 2730: 16 (1600 bytes) fits, 28 (2800) does not
    gpu.calls.clear()
    calls = _count_calls(model)
    batch_singlepoint(inputs, model, autobatcher=True)
    assert gpu.calls == []  # nothing ran at 56
    assert max(calls) == 16 and sum(calls) == 60
    plan = model._kit_batch_plans[((True, True, True), 0.7)]
    assert plan["stop"] == "next size over the memory cap" and plan["complete"]


def test_out_of_memory_ends_the_measurement_and_other_errors_raise(monkeypatch):
    model = _lj_model()
    gpu = _FakeGPU(monkeypatch, oom_at=8)
    calls = _count_calls(model)
    results = batch_singlepoint(_copies(_bulk(), 40), model, autobatcher=True)
    assert gpu.calls == [1, 2, 4, 8]
    assert max(calls) == 4 and sum(calls) == 40  # the failed batch ran again, at 4
    assert all(np.isfinite(r.get_potential_energy()) for r in results)

    def broken(model, state):
        raise RuntimeError("an unrelated failure")

    monkeypatch.setattr(batch_module, "_call", broken)
    with pytest.raises(RuntimeError, match="unrelated"):
        batch_singlepoint(_copies(_bulk(), 3), _lj_model(), autobatcher=True)


def test_a_later_larger_input_carries_on_measuring(monkeypatch):
    gpu = _FakeGPU(monkeypatch)
    model = _lj_model()

    calls = _count_calls(model)
    batch_singlepoint(_copies(_bulk(), 40), model, autobatcher=True)
    assert calls == [1, 1, 2, 4, 8, 16, 8]  # the input ran out
    assert gpu.calls == calls[1:]

    calls.clear()
    gpu.calls.clear()
    batch_singlepoint(_copies(_bulk(), 80), model, autobatcher=True)
    assert gpu.calls == calls == [32, 48]  # carries on at 32 instead of starting over


@pytest.mark.parametrize(("bytes_per", "expected"), [(1.0, [5]), (150.0, [4, 1])])
def test_a_slightly_larger_input_stays_whole_only_under_the_cap(monkeypatch, bytes_per, expected):
    """MD's probe held its whole input at 4; 5 fit in one batch only if 5/4 of its memory does."""
    _FakeGPU(monkeypatch, bytes_per=bytes_per, free=1000.0)  # cap: 700 bytes
    model = _lj_model()
    batch_md(_copies(_bulk(), 4), model, autobatcher=True, temperature_K=100, steps=1, seed=0)
    (plan,) = model._kit_batch_plans.values()
    assert plan["stop"] == "input" and plan["measured"][-1][:2] == (4, 4 * bytes_per)

    calls = _count_calls(model)
    batch_singlepoint(_copies(_bulk(), 5), model, autobatcher=True)
    assert calls == expected


def test_relax_and_md_batch_in_flight_under_the_plan(monkeypatch):
    _FakeGPU(monkeypatch, bytes_per=100.0, free=200.0)  # cap 140: one per batch
    model = _lj_model()
    inputs = _copies(_bulk(), 3)
    for k, atoms in enumerate(inputs):
        atoms.rattle(0.1, seed=20 + k)

    batch_relax(inputs, model, autobatcher=True, fmax=0.01, max_steps=5)  # plans
    calls = _count_calls(model)
    relaxed = batch_relax(inputs, model, autobatcher=True, fmax=0.01, max_steps=500)
    assert max(calls) == 1
    reference = batch_relax(inputs, _lj_model(), autobatcher=False, fmax=0.01, max_steps=500)
    for got, want in zip(relaxed, reference):
        assert got.info["converged"] and want.info["converged"]
        assert got.get_potential_energy() == pytest.approx(want.get_potential_energy(), abs=1e-6)

    calls.clear()
    frames = batch_md(inputs, model, autobatcher=True, temperature_K=100, steps=3, seed=0)
    assert len(frames) == 3 and max(calls) == 1


def test_relaxed_structures_reuse_the_plan(monkeypatch):
    """A slab's metric follows its bounding box, which relaxation changes."""
    gpu = _FakeGPU(monkeypatch)
    model = _lj_model()
    inputs = [_slab(), _slab()]
    inputs[1].rattle(0.2, seed=7)

    relaxed = batch_relax(inputs, model, autobatcher=True, fmax=0.05, max_steps=200)
    measured = len(gpu.calls)
    batch_singlepoint(relaxed, model, autobatcher=True)
    assert len(gpu.calls) == measured


def test_a_torch_sim_batcher_is_used_as_it_is():
    model = _lj_model()
    inputs = _copies(_bulk(), 4)
    calls = _count_calls(model)
    batcher = ts.BinningAutoBatcher(
        model=model, memory_scales_with="n_atoms", max_memory_scaler=17
    )
    results = batch_singlepoint(inputs, model, autobatcher=batcher)
    assert calls == [2, 2]
    assert all(np.isfinite(r.get_potential_energy()) for r in results)


@pytest.mark.parametrize("fraction", [0.0, -0.1, 0.96, 1.0])
def test_memory_fraction_is_checked(fraction):
    with pytest.raises(ValueError, match="max_memory_fraction"):
        batch_singlepoint([_bulk()], _lj_model(), max_memory_fraction=fraction)


def test_bins_pack_largest_first_within_the_limit():
    from ase_calculator_kit.batch import _bins

    assert _bins(np.array([5.0, 3.0, 3.0, 2.0, 1.0]), 6.0) == [[0, 4], [1, 2], [3]]
    assert _bins(np.array([1.0, 2.0]), None) == [[0, 1]]


@pytest.mark.parametrize("scales", ["n_atoms", "n_atoms_x_density"])
def test_memory_metrics_match_torch_sim(scales):
    from types import SimpleNamespace

    from ase_calculator_kit.batch import _memory_metrics

    model = SimpleNamespace(memory_scales_with=scales, dtype=torch.float64)
    for group in ([_bulk(), _bulk().repeat((2, 1, 1))], [_slab(), _slab()], [_cluster()]):
        state = ts.io.atoms_to_state(group, "cpu", torch.float64)
        expected = ts.autobatching.calculate_memory_scalers(state, scales)
        np.testing.assert_allclose(_memory_metrics(group, model), expected, rtol=1e-12)


def test_a_model_that_needs_one_pbc_gets_one():
    """torch-sim 0.7 stores pbc per system; NequIP expands one triple."""
    plain = _lj_model()
    state = to_batch_state([_slab(), _slab()], plain)
    before = state.pbc.clone()

    class ExpandsOnePbc(type(plain.base)):
        def forward(self, given, **kwargs):
            pbc = given.pbc.unsqueeze(0).expand(given.n_systems, 3)  # as nequip does
            assert pbc.tolist() == [[True, True, False]] * 2
            assert torch.equal(given.positions, state.positions)
            return super().forward(state, **kwargs)

    base = ExpandsOnePbc(
        sigma=2.3, epsilon=0.05, cutoff=6.0, device=torch.device("cpu"),
        dtype=torch.float64, compute_stress=True,
    )
    model = KitBatchModel(base, settings={}, shared_pbc=True)

    torch.testing.assert_close(model(state)["forces"], plain(state)["forces"])
    assert torch.equal(state.pbc, before)  # the caller's state keeps its own

    if state.pbc.ndim == 2:  # torch-sim 0.6 cannot hold mixed pbc at all
        mixed = ts.concatenate_states([state, to_batch_state([_cluster()], plain)])
        with pytest.raises(ValueError, match="one pbc for the whole batch"):
            model(mixed)


def test_optimizer_settings_reach_init_and_step():
    """ts.optimize gives **kwargs to the step only; init settings must not raise."""
    from ase_calculator_kit.batch import _split_optimizer_kwargs

    init, step = _split_optimizer_kwargs(
        ts, ts.Optimizer.fire, {"dt_start": 0.05, "dt_max": 0.5, "alpha_start": 0.2}
    )
    assert init == {"dt_start": 0.05, "alpha_start": 0.2}
    assert step == {"dt_max": 0.5, "alpha_start": 0.2}

    init, step = _split_optimizer_kwargs(ts, ts.Optimizer.bfgs, {"max_step": 0.1})
    assert init == {"max_step": 0.1} and step == {}
    init, step = _split_optimizer_kwargs(ts, ts.Optimizer.lbfgs, {"max_step": 0.1})
    assert init == {} and step == {"max_step": 0.1}

    with pytest.raises(TypeError, match="'maxstep'.*max_step"):
        _split_optimizer_kwargs(ts, ts.Optimizer.bfgs, {"maxstep": 0.1})


@pytest.mark.parametrize(
    ("optimizer", "settings", "fmax"),
    [
        ("fire", {"dt_start": 0.05, "dt_max": 0.5}, 0.01),
        ("lbfgs", {"max_history": 10, "max_step": 0.1}, 0.01),
        ("bfgs", {"max_step": 0.1, "alpha": 50.0}, 0.01),
        ("gradient_descent", {}, 0.05),  # steepest descent crawls to 0.01
    ],
)
def test_every_optimizer_relaxes_and_honours_fixatoms(optimizer, settings, fmax):
    model = _lj_model()
    slab = _slab()
    fixed = slab.constraints[0].get_indices()

    relaxed, cluster = batch_relax(
        [slab, _cluster()], model, optimizer=optimizer, fmax=fmax, max_steps=3000, **settings
    )

    np.testing.assert_allclose(relaxed.positions[fixed], slab.positions[fixed], atol=1e-12)
    assert relaxed.info["converged"] and cluster.info["converged"]
    assert np.linalg.norm(relaxed.get_forces(), axis=1).max() < fmax
