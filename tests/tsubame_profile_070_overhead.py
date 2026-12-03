"""Where batch-mode time goes outside the model, and inside UMA (GPU node only).

Usage::

    python tests/tsubame_profile_070_overhead.py --output /abs/out

Part ``overhead``: SevenNet + D3 on the 256 benchmark slabs; times each step
of ``batch_singlepoint`` separately (state building, torch-sim's memory metric
on GPU and CPU, binning, ``ts.static``, the bare forward pass).

Part ``uma``: ``torch.profiler`` tables of UMA's batch forward pass at 8 and 64
slabs, to see which operations stop scaling.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from tsubame_validation_070_batch import _benchmark_slabs  # noqa: E402

import torch_sim as ts  # noqa: E402
from ase_calculator_kit import batch_singlepoint, get_batch_calculator, to_batch_state  # noqa: E402


def _best(fn, reps: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def overhead(slabs) -> dict:
    model = get_batch_calculator(
        "sevennet", model="7net-omni", modal="matpes_pbe", dispersion=True, device="cuda"
    )
    n = len(slabs)
    state = to_batch_state(slabs, model)
    cpu_state = state.to("cpu")
    scales = model.memory_scales_with
    limit = 1e12
    out = {"n": n, "memory_scales_with": scales}
    steps = {
        "to_batch_state": lambda: to_batch_state(slabs, model),
        "memory_metric_gpu": lambda: ts.autobatching.calculate_memory_scalers(state, scales),
        "memory_metric_cpu": lambda: ts.autobatching.calculate_memory_scalers(cpu_state, scales),
        "binning_load_states": lambda: ts.BinningAutoBatcher(
            model=model, memory_scales_with=scales, max_memory_scaler=limit
        ).load_states(state),
        "forward": lambda: model(state),
        "ts_static_no_batcher": lambda: ts.static(state, model, autobatcher=False),
        "ts_static_with_batcher": lambda: ts.static(
            state, model,
            autobatcher=ts.BinningAutoBatcher(model=model, memory_scales_with=scales, max_memory_scaler=limit),
        ),
        "batch_singlepoint_no_batcher": lambda: batch_singlepoint(slabs, model, autobatcher=False),
    }
    for name, fn in steps.items():
        out[f"{name}_ms_per_structure"] = 1e3 * _best(fn) / n
        print(name, round(out[f"{name}_ms_per_structure"], 3), flush=True)
    batch_singlepoint(slabs, model)  # fills the memory cache
    out["batch_singlepoint_auto_cached_ms_per_structure"] = 1e3 * _best(lambda: batch_singlepoint(slabs, model)) / n
    print("batch_singlepoint auto cached", round(out["batch_singlepoint_auto_cached_ms_per_structure"], 3), flush=True)
    return out


def uma(slabs) -> dict:
    from torch.profiler import ProfilerActivity, profile

    model = get_batch_calculator("uma", task="omat", device="cuda")
    params = list(model.base.parameters())
    out = {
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
        print("uma", n, out[f"wall_ms_per_structure_{n}"], flush=True)
        print(out["tables"][n]["by_cuda"], flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    slabs = _benchmark_slabs(256)
    report = {"gpu": torch.cuda.get_device_name(0), "overhead": overhead(slabs)}
    path = args.output / "profile_070_overhead.json"
    path.write_text(json.dumps(report, indent=1, default=str))
    report["uma"] = uma(slabs)
    path.write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
