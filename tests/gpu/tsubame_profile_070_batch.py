"""Where 0.7.0 batch-mode time goes, on a scheduled GPU node (not a test).

Usage::

    python tests/gpu/tsubame_profile_070_batch.py --output /abs/out [--parts mole,planner]

Every part writes into ``profile_070_batch.json`` as soon as it finishes. The
structures are the benchmark slabs of ``tsubame_validation_070_batch.py``
(37-38 atoms, varying composition, ``pbc=(True, True, False)``).

``throughput``
    SevenNet and UMA, each with and without D3. For N = 1 ... 256 slabs in one
    batch: the batch model's forward pass, the upstream model and the D3 term
    separately, and peak GPU memory, against one ASE call per structure.
``uma_presets``
    UMA on one fixed composition (Pt36 slab with O, rattled frames): every ASE
    ``inference_settings`` preset, steady time per call and deviation from
    ``high-precision``, against batch mode on frames of the same composition.
``overhead``
    SevenNet + D3 on 256 slabs: each step around the forward pass timed on its
    own (state building, torch-sim's memory metric on GPU and CPU, binning,
    ``ts.static`` with and without a batcher, ``batch_singlepoint``).
``uma_profiler``
    ``torch.profiler`` tables of UMA's batch forward pass at 8 and 64 slabs.
``mole``
    UMA with the kit's MOLE split against fairchem's own layer on the same
    state, per N: split/fallback call counts, time, peak memory, largest
    differences in energy, forces and stress next to an upstream rerun (GPU
    scatter-adds are not deterministic), and, as an experiment only, the
    split without activation checkpointing.
``mole_exact``
    The same comparison on the CPU (deterministic, unlike GPU scatter-adds)
    for 8 slabs, with UMA's default checkpoint blocks and with 4096-edge
    blocks, so that the split's block-offset path runs as well. Each case
    also reruns upstream to show the baseline is exact.
``planner``
    SevenNet + D3 and UMA: the first ``batch_singlepoint`` on 256 slabs (which
    chooses the batch size), a repeat, one batch without the planner, and
    relaxations and MD under the plan (torch-sim recomputes the metric of
    partly periodic slabs per structure in float32 there).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from ase.build import add_adsorbate, fcc111

sys.path.insert(0, str(Path(__file__).parent))
from tsubame_validation_070_batch import _benchmark_slabs  # noqa: E402

from ase_calculator_kit import (  # noqa: E402
    batch_md,
    batch_relax,
    batch_singlepoint,
    get_batch_calculator,
    get_calculator,
    to_batch_state,
)

PARTS = ("throughput", "uma_presets", "overhead", "uma_profiler", "mole", "mole_exact", "planner")
THROUGHPUT_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
MOLE_SIZES = (1, 8, 16, 32, 64, 128, 256)
SEVENNET_D3 = {"model": "7net-omni", "modal": "matpes_pbe", "dispersion": True}


# --- helpers ---------------------------------------------------------------

def _best(fn, reps: int = 3) -> float:
    """Best wall time of ``reps`` calls after one warm-up call, seconds."""
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def _timed(fn) -> float:
    """Wall time of one call, seconds (for calls whose first run is the point)."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def _free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _peak(fn) -> float:
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**30


def _ase_call(calc, atoms):
    work = atoms.copy()
    work.calc = calc
    work.get_potential_energy()
    work.get_forces()
    if work.pbc.any():
        work.get_stress()
    return work


def _ase_ms_per_structure(calc, slabs) -> float:
    for atoms in slabs[:6]:  # settle UMA's Nitro -> general fallback first
        _ase_call(calc, atoms)
    seconds = _timed(lambda: [_ase_call(calc, atoms) for atoms in slabs[:64]])
    return 1e3 * seconds / 64


def _outputs(model, state) -> dict:
    out = model(state)
    return {k: out[k].detach().double().cpu().numpy() for k in ("energy", "forces", "stress") if k in out}


def _plans(model) -> dict:
    return {str(k): v for k, v in (getattr(model, "_kit_batch_plans", None) or {}).items()}


def _fixed_frames(count: int):
    base = fcc111("Pt", (3, 3, 4), vacuum=8.0)
    add_adsorbate(base, "O", 1.2, "fcc")
    frames = []
    for i in range(count):
        atoms = base.copy()
        atoms.rattle(0.03, seed=100 + i)
        frames.append(atoms)
    return frames


# --- parts -----------------------------------------------------------------

def throughput(slabs) -> list[dict]:
    records = []
    for backend, kwargs in (
        ("sevennet", {"model": "7net-omni", "modal": "matpes_pbe"}),
        ("sevennet", SEVENNET_D3),
        ("uma", {"task": "omat"}),
        ("uma", {"task": "omat", "dispersion": True}),
    ):
        record: dict = {"backend": backend, "kwargs": kwargs, "sizes": {}}
        calc = get_calculator(backend, device="cuda", **kwargs)
        record["ase_default_ms_per_structure"] = _ase_ms_per_structure(calc, slabs)
        calc = None
        _free()
        if backend == "uma":
            calc = get_calculator(backend, device="cuda", inference_settings="batch", **kwargs)
            record["ase_fp32_batch_preset_ms_per_structure"] = _ase_ms_per_structure(calc, slabs)
            calc = None
            _free()

        model = get_batch_calculator(backend, device="cuda", **kwargs)
        for n in THROUGHPUT_SIZES:
            state = to_batch_state(slabs[:n], model)
            entry: dict = {}
            try:
                entry["total_ms_per_structure"] = 1e3 * _best(lambda: model(state)) / n
                entry["model_ms_per_structure"] = 1e3 * _best(lambda: model.base(state)) / n
                if model.d3 is not None:
                    entry["d3_ms_per_structure"] = 1e3 * _best(lambda: model.d3(state)) / n
                entry["peak_gib"] = _peak(lambda: model(state))
            except torch.OutOfMemoryError as exc:
                entry["oom"] = str(exc).splitlines()[0]
            record["sizes"][n] = entry
            print("throughput", backend, kwargs, n, entry, flush=True)
            state = None
            _free()
        model = None
        _free()
        records.append(record)
    return records


def uma_presets() -> dict:
    frames = _fixed_frames(20)
    natoms = len(frames[0])
    record: dict = {"n_atoms": natoms, "presets": {}}
    results = {}
    for preset in ("nitro", "multigpu", "high-precision", "batch"):
        start = time.perf_counter()
        calc = get_calculator("uma", task="omat", device="cuda", inference_settings=preset)
        build = time.perf_counter() - start
        energies, forces, times = [], [], []
        for atoms in frames:
            start = time.perf_counter()
            done = _ase_call(calc, atoms)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            energies.append(done.get_potential_energy())
            forces.append(done.get_forces(apply_constraint=False))
        predictor = calc.predictor
        results[preset] = (np.array(energies), np.array(forces))
        record["presets"][preset] = {
            "build_s": build,
            "first_call_s": times[0],
            "steady_ms": 1e3 * float(np.mean(times[5:])),
            "nitro": bool(predictor.inference_settings.nitro),
            "model_class": type(predictor.model.module).__name__,
        }
        print("preset", preset, record["presets"][preset], flush=True)
        calc = predictor = None
        _free()
    ref_e, ref_f = results["high-precision"]
    for preset, (e, f) in results.items():
        record["presets"][preset]["max_dE_meV_per_atom_vs_hp"] = 1e3 * float(np.abs(e - ref_e).max()) / natoms
        record["presets"][preset]["rmse_dF_vs_hp"] = float(np.sqrt(((f - ref_f) ** 2).mean()))

    model = get_batch_calculator("uma", task="omat", device="cuda")
    many = _fixed_frames(64)
    for n in (1, 16, 64):
        state = to_batch_state(many[:n], model)
        record[f"batch_mode_ms_per_structure_{n}"] = 1e3 * _best(lambda: model(state)) / n
    e_batch = model(to_batch_state(frames, model))["energy"].detach().cpu().numpy()
    record["batch_mode_max_dE_meV_per_atom_vs_hp"] = 1e3 * float(np.abs(e_batch - ref_e).max()) / natoms
    print("batch mode", {k: v for k, v in record.items() if k.startswith("batch_mode")}, flush=True)
    model = state = None
    _free()
    return record


def overhead(slabs) -> dict:
    import torch_sim as ts

    model = get_batch_calculator("sevennet", device="cuda", **SEVENNET_D3)
    n = len(slabs)
    state = to_batch_state(slabs, model)
    cpu_state = state.to("cpu")
    scales = model.memory_scales_with
    limit = 1e12

    def batcher():
        return ts.BinningAutoBatcher(model=model, memory_scales_with=scales, max_memory_scaler=limit)

    out: dict = {"n": n, "memory_scales_with": scales}
    steps = {
        "to_batch_state": lambda: to_batch_state(slabs, model),
        "memory_metric_gpu": lambda: ts.autobatching.calculate_memory_scalers(state, scales),
        "memory_metric_cpu": lambda: ts.autobatching.calculate_memory_scalers(cpu_state, scales),
        "binning_load_states": lambda: batcher().load_states(state),
        "forward": lambda: model(state),
        "ts_static_no_batcher": lambda: ts.static(state, model, autobatcher=False),
        "ts_static_with_batcher": lambda: ts.static(state, model, autobatcher=batcher()),
        "batch_singlepoint_one_batch": lambda: batch_singlepoint(slabs, model, autobatcher=False),
    }
    for name, fn in steps.items():
        out[f"{name}_ms_per_structure"] = 1e3 * _best(fn) / n
        print("overhead", name, round(out[f"{name}_ms_per_structure"], 3), flush=True)
    batch_singlepoint(slabs, model)  # chooses and keeps the batch size
    out["batch_singlepoint_auto_planned_ms_per_structure"] = 1e3 * _best(lambda: batch_singlepoint(slabs, model)) / n
    out["plans"] = _plans(model)
    print("overhead planned", round(out["batch_singlepoint_auto_planned_ms_per_structure"], 3), flush=True)
    model = state = cpu_state = None
    _free()
    return out


def uma_profiler(slabs) -> dict:
    from torch.profiler import ProfilerActivity, profile

    model = get_batch_calculator("uma", task="omat", device="cuda")
    params = list(model.base.parameters())
    out: dict = {
        "n_params": sum(p.numel() for p in params),
        "params_requiring_grad": sum(p.requires_grad for p in params),
        "tables": {},
    }
    for n in (8, 64):
        state = to_batch_state(slabs[:n], model)
        for _ in range(2):
            model(state)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            model(state)
            torch.cuda.synchronize()
        averages = prof.key_averages()
        out["tables"][n] = {
            "by_cuda": averages.table(sort_by="cuda_time_total", row_limit=25),
            "by_cpu": averages.table(sort_by="cpu_time_total", row_limit=25),
        }
        out[f"wall_ms_per_structure_{n}"] = 1e3 * _best(lambda: model(state)) / n
        print("uma_profiler", n, out[f"wall_ms_per_structure_{n}"], flush=True)
        print(out["tables"][n]["by_cuda"], flush=True)
    model = state = None
    _free()
    return out


def mole(slabs) -> dict:
    from fairchem.core.models.uma.nn.mole import MOLE

    from ase_calculator_kit.backends.mlip import _fairchem_mole

    model = get_batch_calculator("uma", task="omat", device="cuda")
    root = model.base.predictor.model
    layers = [m for m in root.modules() if getattr(m, "_kit_split_mole", False)]
    record: dict = {
        "split_layers": len(layers),
        "mole_layers": sum(type(m) is MOLE for m in root.modules()),
        "sizes": {},
    }
    counts = {"split": 0, "fallback": 0}
    original_overlaps = _fairchem_mole._overlaps
    original_forward = MOLE.forward

    def counted_overlaps(*a):
        counts["split"] += 1
        return original_overlaps(*a)

    def counted_forward(self, x):
        counts["fallback"] += 1
        return original_forward(self, x)

    def upstream():
        for layer in layers:
            vars(layer).pop("forward", None)

    def split():
        for layer in layers:
            layer.forward = types.MethodType(_fairchem_mole._split_forward, layer)

    chunked = [m for m in root.modules() if hasattr(m, "activation_checkpoint_chunk_size")]
    chunk_sizes = [m.activation_checkpoint_chunk_size for m in chunked]
    record["checkpoint_chunk_sizes"] = sorted({str(c) for c in chunk_sizes})

    for n in MOLE_SIZES:
        state = to_batch_state(slabs[:n], model)
        entry: dict = {"n_atoms": int(state.n_atoms)}
        try:
            split()
            _fairchem_mole._overlaps = counted_overlaps
            MOLE.forward = counted_forward
            counts.update(split=0, fallback=0)
            model(state)
            entry["calls_split"], entry["calls_fallback"] = counts["split"], counts["fallback"]
        finally:
            _fairchem_mole._overlaps = original_overlaps
            MOLE.forward = original_forward
        try:
            split()
            entry["split_ms_per_structure"] = 1e3 * _best(lambda: model(state)) / n
            entry["split_peak_gib"] = _peak(lambda: model(state))
            got = _outputs(model, state)
            upstream()
            entry["upstream_ms_per_structure"] = 1e3 * _best(lambda: model(state)) / n
            entry["upstream_peak_gib"] = _peak(lambda: model(state))
            want = _outputs(model, state)
            again = _outputs(model, state)
            for key in got:
                entry[f"max_abs_d_{key}"] = float(np.abs(got[key] - want[key]).max())
                entry[f"upstream_rerun_max_abs_d_{key}"] = float(np.abs(again[key] - want[key]).max())
            split()
            for m in chunked:
                m.activation_checkpoint_chunk_size = None
            entry["split_no_checkpoint_ms_per_structure"] = 1e3 * _best(lambda: model(state)) / n
            entry["split_no_checkpoint_peak_gib"] = _peak(lambda: model(state))
        except torch.OutOfMemoryError as exc:
            entry["oom"] = str(exc).splitlines()[0]
        finally:
            for m, c in zip(chunked, chunk_sizes):
                m.activation_checkpoint_chunk_size = c
            split()
        record["sizes"][n] = entry
        print("mole", n, entry, flush=True)
        state = None
        _free()
    model = None
    _free()
    return record


def mole_exact(slabs) -> dict:
    from fairchem.core.models.uma.nn.mole import MOLE

    from ase_calculator_kit.backends.mlip import _fairchem_mole

    torch.use_deterministic_algorithms(True, warn_only=True)
    model = get_batch_calculator("uma", task="omat", device="cpu")
    root = model.base.predictor.model
    layers = [m for m in root.modules() if getattr(m, "_kit_split_mole", False)]
    chunked = [m for m in root.modules() if hasattr(m, "activation_checkpoint_chunk_size")]
    default = [m.activation_checkpoint_chunk_size for m in chunked]
    state = to_batch_state(slabs[:8], model)
    record: dict = {"n_slabs": 8, "n_atoms": int(state.n_atoms), "split_layers": len(layers), "cases": {}}
    counts = {"split": 0, "fallback": 0}
    original_overlaps = _fairchem_mole._overlaps
    original_forward = MOLE.forward

    def counted_overlaps(*a):
        counts["split"] += 1
        return original_overlaps(*a)

    def counted_forward(self, x):
        counts["fallback"] += 1
        return original_forward(self, x)

    try:
        for label, chunk in (("default blocks", None), ("4096-edge blocks", 4096)):
            for m, c in zip(chunked, default):
                m.activation_checkpoint_chunk_size = c if chunk is None else chunk
            entry: dict = {}
            for layer in layers:
                layer.forward = types.MethodType(_fairchem_mole._split_forward, layer)
            _fairchem_mole._overlaps = counted_overlaps
            MOLE.forward = counted_forward
            counts.update(split=0, fallback=0)
            try:
                got = _outputs(model, state)
            finally:
                _fairchem_mole._overlaps = original_overlaps
                MOLE.forward = original_forward
            entry["calls_split"], entry["calls_fallback"] = counts["split"], counts["fallback"]
            for layer in layers:
                vars(layer).pop("forward", None)
            want = _outputs(model, state)
            again = _outputs(model, state)
            for key in got:
                entry[f"max_abs_d_{key}"] = float(np.abs(got[key] - want[key]).max())
                entry[f"upstream_rerun_max_abs_d_{key}"] = float(np.abs(again[key] - want[key]).max())
            record["cases"][label] = entry
            print("mole_exact", label, entry, flush=True)
    finally:
        for m, c in zip(chunked, default):
            m.activation_checkpoint_chunk_size = c
        for layer in layers:
            layer.forward = types.MethodType(_fairchem_mole._split_forward, layer)
        torch.use_deterministic_algorithms(False)
    model = state = None
    _free()
    return record


def planner(slabs) -> list[dict]:
    records = []
    for backend, kwargs in (("sevennet", SEVENNET_D3), ("uma", {"task": "omat"})):
        record: dict = {"backend": backend, "kwargs": kwargs}
        try:
            start = time.perf_counter()
            model = get_batch_calculator(backend, device="cuda", **kwargs)
            record["load_s"] = time.perf_counter() - start
            n = len(slabs)
            first: list = []
            record["singlepoint_first_call_s"] = _timed(lambda: first.extend(batch_singlepoint(slabs, model)))
            record["plans_after_first_call"] = _plans(model)
            record["singlepoint_repeat_ms_per_structure"] = (
                1e3 * _timed(lambda: batch_singlepoint(slabs, model)) / n
            )
            try:
                one: list = []
                seconds = _timed(lambda: one.extend(batch_singlepoint(slabs, model, autobatcher=False)))
                record["singlepoint_one_batch_ms_per_structure"] = 1e3 * seconds / n
                record["planned_vs_one_batch_max_abs_dE"] = float(
                    max(abs(a.get_potential_energy() - b.get_potential_energy()) for a, b in zip(first, one))
                )
            except torch.OutOfMemoryError as exc:
                record["singlepoint_one_batch_oom"] = str(exc).splitlines()[0]
            _free()

            relaxed: list = []
            record["relax_s"] = _timed(
                lambda: relaxed.extend(batch_relax(slabs[:64], model, fmax=0.05, max_steps=500))
            )
            record["relax_converged"] = int(sum(a.info["converged"] for a in relaxed))
            record["plans_after_relax"] = _plans(model)
            frames: list = []
            record["md_s"] = _timed(
                lambda: frames.extend(batch_md(slabs[:32], model, temperature_K=300, steps=20, seed=1))
            )
            record["md_finite"] = bool(all(np.isfinite(f.get_potential_energy()) for f in frames))
        except Exception as exc:  # noqa: BLE001 - report and go on
            record["error"] = repr(exc)
        print("planner", backend, {k: v for k, v in record.items() if not k.startswith("plans")}, flush=True)
        records.append(record)
        model = None
        _free()
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", default=",".join(PARTS))
    args = parser.parse_args()
    parts = [p for p in args.parts.split(",") if p]
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        parser.error(f"unknown parts {unknown}; choose from {', '.join(PARTS)}")
    args.output.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "git_commit": os.environ.get("AKIT_COMMIT", "unknown"),
        "free_gib_at_start": torch.cuda.mem_get_info()[0] / 2**30,
    }
    path = args.output / "profile_070_batch.json"
    slabs = _benchmark_slabs(256)
    runners = {
        "throughput": lambda: throughput(slabs),
        "uma_presets": uma_presets,
        "overhead": lambda: overhead(slabs),
        "uma_profiler": lambda: uma_profiler(slabs),
        "mole": lambda: mole(slabs),
        "mole_exact": lambda: mole_exact(slabs),
        "planner": lambda: planner(slabs),
    }
    for part in parts:
        report[part] = runners[part]()
        path.write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
