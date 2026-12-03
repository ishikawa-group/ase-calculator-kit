"""The batch-size planner and UMA's MOLE split on a GPU node (not a test).

Usage::

    python tests/tsubame_profile_070_planner.py --output /abs/out [--parts mole,planner]

Part ``mole``: UMA batch model on the benchmark slabs. For each N it counts
how many MOLE calls took the kit's split and how many fell back to upstream,
times the forward pass with the split and with the upstream method on the
same state, records peak memory, and the largest differences in energy,
forces and stress between the two. As an experiment only, it also times the
split with activation checkpointing switched off.

Part ``planner``: SevenNet + D3 and UMA. The first ``batch_singlepoint`` on
256 slabs (which chooses the batch size), a repeat call, one batch without
the planner, and relaxations and MD under the plan (partly periodic slabs,
so torch-sim recomputes the metric per structure in float32).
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

sys.path.insert(0, str(Path(__file__).parent))
from tsubame_validation_070_batch import _benchmark_slabs  # noqa: E402

from ase_calculator_kit import (  # noqa: E402
    batch_md,
    batch_relax,
    batch_singlepoint,
    get_batch_calculator,
    to_batch_state,
)
from ase_calculator_kit.backends.mlip import _fairchem_mole  # noqa: E402

SIZES = (1, 8, 16, 32, 64, 128, 256)


def _sync() -> None:
    torch.cuda.synchronize()


def _best(fn, reps: int = 3) -> float:
    fn()
    _sync()
    best = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        _sync()
        best = min(best, time.perf_counter() - start)
    return best


def _free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _outputs(model, state) -> dict:
    out = model(state)
    return {k: out[k].detach().double().cpu().numpy() for k in ("energy", "forces", "stress") if k in out}


def mole(slabs) -> dict:
    from fairchem.core.models.uma.nn.mole import MOLE

    model = get_batch_calculator("uma", task="omat", device="cuda")
    root = model.base.predictor.model
    layers = [m for m in root.modules() if getattr(m, "_kit_split_mole", False)]
    record: dict = {"split_layers": len(layers), "mole_layers": sum(type(m) is MOLE for m in root.modules()),
                    "sizes": {}}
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

    for n in SIZES:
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
            torch.cuda.reset_peak_memory_stats()
            entry["split_ms_per_structure"] = 1e3 * _best(lambda: model(state)) / n
            entry["split_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            got = _outputs(model, state)
            upstream()
            torch.cuda.reset_peak_memory_stats()
            entry["upstream_ms_per_structure"] = 1e3 * _best(lambda: model(state)) / n
            entry["upstream_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            want = _outputs(model, state)
            again = _outputs(model, state)  # GPU scatter-adds are not deterministic
            for key in got:
                entry[f"max_abs_d_{key}"] = float(np.abs(got[key] - want[key]).max())
                entry[f"upstream_rerun_max_abs_d_{key}"] = float(np.abs(again[key] - want[key]).max())
            split()
            for m in chunked:
                m.activation_checkpoint_chunk_size = None
            torch.cuda.reset_peak_memory_stats()
            entry["split_no_checkpoint_ms_per_structure"] = 1e3 * _best(lambda: model(state)) / n
            entry["split_no_checkpoint_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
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


def _plans(model) -> dict:
    plans = getattr(model, "_kit_batch_plans", {}) or {}
    return {str(k): v for k, v in plans.items()}


def planner(backend: str, kwargs: dict, slabs) -> dict:
    record: dict = {"backend": backend, "kwargs": kwargs}
    start = time.perf_counter()
    model = get_batch_calculator(backend, device="cuda", **kwargs)
    record["load_s"] = time.perf_counter() - start
    n = len(slabs)

    _sync()
    start = time.perf_counter()
    first = batch_singlepoint(slabs, model)
    _sync()
    record["singlepoint_first_call_s"] = time.perf_counter() - start
    record["plans_after_first_call"] = _plans(model)
    start = time.perf_counter()
    batch_singlepoint(slabs, model)
    _sync()
    record["singlepoint_repeat_ms_per_structure"] = 1e3 * (time.perf_counter() - start) / n
    try:
        start = time.perf_counter()
        one = batch_singlepoint(slabs, model, autobatcher=False)
        _sync()
        record["singlepoint_one_batch_ms_per_structure"] = 1e3 * (time.perf_counter() - start) / n
        record["planned_vs_one_batch_max_abs_dE"] = float(
            max(abs(a.get_potential_energy() - b.get_potential_energy()) for a, b in zip(first, one))
        )
    except torch.OutOfMemoryError as exc:
        record["singlepoint_one_batch_oom"] = str(exc).splitlines()[0]
    _free()

    relax_inputs = slabs[:64]
    start = time.perf_counter()
    relaxed = batch_relax(relax_inputs, model, fmax=0.05, max_steps=500)
    _sync()
    record["relax_s"] = time.perf_counter() - start
    record["relax_converged"] = int(sum(a.info["converged"] for a in relaxed))
    record["plans_after_relax"] = _plans(model)

    start = time.perf_counter()
    frames = batch_md(slabs[:32], model, temperature_K=300, steps=20, seed=1)
    _sync()
    record["md_s"] = time.perf_counter() - start
    record["md_finite"] = bool(all(np.isfinite(f.get_potential_energy()) for f in frames))
    print("planner", backend, kwargs, {k: v for k, v in record.items() if not k.startswith("plans")}, flush=True)
    model = None
    _free()
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", default="mole,planner")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "git_commit": os.environ.get("AKIT_COMMIT", "unknown"),
        "free_gib_at_start": torch.cuda.mem_get_info()[0] / 2**30,
        "planner": [],
    }
    path = args.output / "profile_070_planner.json"
    slabs = _benchmark_slabs(256)
    parts = args.parts.split(",")
    if "mole" in parts:
        report["mole"] = mole(slabs)
        path.write_text(json.dumps(report, indent=1, default=str))
    if "planner" in parts:
        for backend, kwargs in (
            ("sevennet", {"model": "7net-omni", "modal": "matpes_pbe", "dispersion": True}),
            ("uma", {"task": "omat"}),
        ):
            try:
                report["planner"].append(planner(backend, kwargs, slabs))
            except Exception as exc:  # noqa: BLE001 - report and go on
                report["planner"].append({"backend": backend, "kwargs": kwargs, "error": repr(exc)})
                print("ERROR", backend, repr(exc), flush=True)
            path.write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
