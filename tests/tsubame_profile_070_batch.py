"""Where batch-mode time goes, on a scheduled GPU node (not a test).

Usage::

    python tests/tsubame_profile_070_batch.py --output /abs/out

Part ``throughput``: SevenNet and UMA, each with and without D3, on the
benchmark slabs of ``tsubame_validation_070_batch.py`` (37-38 atoms, varying
composition). For N = 1 ... 256 structures in one batch it times the batch
model's forward pass (energy, forces, stress), the upstream model and the D3
term separately, and the peak GPU memory, against one ASE call per structure.

Part ``uma_presets``: UMA alone on one fixed composition (a Pt36 slab with O,
rattled frames): every ASE ``inference_settings`` preset, steady time per call
and deviation from ``high-precision``, against batch mode on 64 frames of the
same composition.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase.build import add_adsorbate, fcc111

sys.path.insert(0, str(Path(__file__).parent))
from tsubame_validation_070_batch import _benchmark_slabs  # noqa: E402

from ase_calculator_kit import get_batch_calculator, get_calculator, to_batch_state  # noqa: E402

SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _sync_time(fn, reps: int = 3) -> float:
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


def _ase_call(calc, atoms):
    work = atoms.copy()
    work.calc = calc
    work.get_potential_energy()
    work.get_forces()
    if work.pbc.any():
        work.get_stress()
    return work


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def _peak(fn) -> float:
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**30


def throughput(backend: str, kwargs: dict, slabs) -> dict:
    record: dict = {"backend": backend, "kwargs": kwargs, "sizes": {}}
    calc = get_calculator(backend, device="cuda", **kwargs)
    for atoms in slabs[:6]:  # settle UMA's Nitro -> general fallback first
        _ase_call(calc, atoms)
    start = time.perf_counter()
    for atoms in slabs[:64]:
        _ase_call(calc, atoms)
    torch.cuda.synchronize()
    record["ase_default_ms_per_structure"] = 1e3 * (time.perf_counter() - start) / 64
    del calc
    _free()
    if backend == "uma":
        calc = get_calculator(backend, device="cuda", inference_settings="batch", **kwargs)
        for atoms in slabs[:6]:
            _ase_call(calc, atoms)
        start = time.perf_counter()
        for atoms in slabs[:64]:
            _ase_call(calc, atoms)
        torch.cuda.synchronize()
        record["ase_fp32_batch_preset_ms_per_structure"] = 1e3 * (time.perf_counter() - start) / 64
        del calc
        _free()

    model = get_batch_calculator(backend, device="cuda", **kwargs)
    for n in SIZES:
        state = to_batch_state(slabs[:n], model)
        entry: dict = {}
        try:
            entry["total_ms_per_structure"] = 1e3 * _sync_time(lambda: model(state)) / n
            entry["model_ms_per_structure"] = 1e3 * _sync_time(lambda: model.base(state)) / n
            if model.d3 is not None:
                entry["d3_ms_per_structure"] = 1e3 * _sync_time(lambda: model.d3(state)) / n
            entry["peak_gib"] = _peak(lambda: model(state))
        except torch.OutOfMemoryError as exc:
            entry["oom"] = str(exc).splitlines()[0]
        record["sizes"][n] = entry
        print(backend, kwargs, n, entry, flush=True)
        state = None
        _free()
    if backend == "uma":
        # Experiment only: does TF32 speed up the FP32 batch preset?
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            for n in (64, 256):
                state = to_batch_state(slabs[:n], model)
                record[f"model_tf32_ms_per_structure_{n}"] = 1e3 * _sync_time(lambda: model.base(state)) / n
                state = None
        finally:
            torch.set_float32_matmul_precision(previous)
    model = None
    _free()
    return record


def _fixed_frames(count: int):
    base = fcc111("Pt", (3, 3, 4), vacuum=8.0)
    add_adsorbate(base, "O", 1.2, "fcc")
    frames = []
    for i in range(count):
        atoms = base.copy()
        atoms.rattle(0.03, seed=100 + i)
        frames.append(atoms)
    return frames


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
        del calc, predictor
        _free()
    ref_e, ref_f = results["high-precision"]
    for preset, (e, f) in results.items():
        record["presets"][preset]["max_dE_meV_per_atom_vs_hp"] = 1e3 * float(np.abs(e - ref_e).max()) / natoms
        record["presets"][preset]["rmse_dF_vs_hp"] = float(np.sqrt(((f - ref_f) ** 2).mean()))

    model = get_batch_calculator("uma", task="omat", device="cuda")
    many = _fixed_frames(64)
    for n in (1, 16, 64):
        state = to_batch_state(many[:n], model)
        record[f"batch_mode_ms_per_structure_{n}"] = 1e3 * _sync_time(lambda: model(state)) / n
        state = None
    state = to_batch_state(frames, model)
    out = model(state)
    e_batch = out["energy"].detach().cpu().numpy()
    record["batch_mode_max_dE_meV_per_atom_vs_hp"] = 1e3 * float(np.abs(e_batch - ref_e).max()) / natoms
    print("batch mode", {k: v for k, v in record.items() if k.startswith("batch_mode")}, flush=True)
    model = state = None
    _free()
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", default="throughput,uma_presets")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "git_commit": os.environ.get("AKIT_COMMIT", "unknown"),
        "throughput": [],
    }
    path = args.output / "profile_070_batch.json"
    parts = args.parts.split(",")
    if "throughput" in parts:
        slabs = _benchmark_slabs(256)
        for backend, kwargs in (
            ("sevennet", {"model": "7net-omni", "modal": "matpes_pbe"}),
            ("sevennet", {"model": "7net-omni", "modal": "matpes_pbe", "dispersion": True}),
            ("uma", {"task": "omat"}),
            ("uma", {"task": "omat", "dispersion": True}),
        ):
            report["throughput"].append(throughput(backend, kwargs, slabs))
            path.write_text(json.dumps(report, indent=1, default=str))
    if "uma_presets" in parts:
        report["uma_presets"] = uma_presets()
        path.write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
