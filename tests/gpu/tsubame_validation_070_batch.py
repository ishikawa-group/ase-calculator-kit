"""Manual GPU check of 0.7.0 batch mode; run only on a scheduled GPU node.

Usage::

    python tests/gpu/tsubame_validation_070_batch.py --output /abs/out --backends sevennet,uma
    python tests/gpu/tsubame_validation_070_batch.py --output /abs/out --benchmark sevennet

For every configuration it builds ``get_calculator(...)`` (ASE, one structure
per call) and ``get_batch_calculator(...)`` (torch-sim, all structures in one
batch) with the same arguments and asserts, per structure:

- energy per atom, forces and (periodic) stress agree within the gates below;
- ``batch_relax`` keeps FixAtoms atoms in place, reports convergence, and the
  ASE calculator agrees that the relaxed forces are below ``fmax``;
- ``batch_md`` runs and returns finite energies and a plausible temperature.

``--benchmark`` times ASE loops against the batch helpers on many slabs. Every
claimed check has an assertion; the JSON summary is written even on failure,
and a failure exits 1.

Run ``--backends nequip`` in a process of its own: loading a NequIP model sets
torch's default dtype to float64 for the rest of the process (nequip 0.18,
ASE and batch path alike), after which SevenNet's ASE calculator and UMA's
Nitro path raise dtype errors. Each record notes the default dtype it ran with.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc111, molecule
from ase.constraints import FixAtoms
from ase.optimize import FIRE

from ase_calculator_kit import (
    batch_md,
    batch_relax,
    batch_singlepoint,
    get_batch_calculator,
    get_calculator,
)

#: The batch path builds edge vectors from float32 positions in some upstream
#: torch-sim interfaces where the ASE path uses float64, and sums in another
#: order: round-off, not physics. A wrong modal/task/head, a lost D3 term or a
#: dropped charge moves energies by 1e-2 eV/atom or more.
ENERGY_TOL_EV_PER_ATOM = 1e-4


def _energy_tol(energy: float, n_atoms: int) -> float:
    """1e-4 eV/atom, or two float32 spacings of the total energy per atom.

    An OMol25 model's total energy for OH- is about -2060 eV, where one
    float32 spacing is 2.4e-4 eV: for two atoms the plain gate is finer than
    float32 can resolve, and batch composition alone moves it by a spacing.
    """
    spacing = float(np.spacing(np.float32(abs(energy))))
    return max(ENERGY_TOL_EV_PER_ATOM, 2 * spacing / n_atoms)
FORCE_TOL_EV_PER_A = 5e-3
STRESS_TOL_EV_PER_A3 = 1e-3
FMAX = 0.05


def _versions() -> dict:
    out = {}
    for name in (
        "ase-calculator-kit", "torch", "torch-sim-atomistic", "nvalchemi-toolkit-ops",
        "sevenn", "fairchem-core", "mattersim", "nequip", "mace-torch", "orb-models",
        "torch-dftd", "ase", "flashtp-e3nn",
    ):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    # The tree is copied to the GPU node without .git; run.sh exports the hash.
    out["git_commit"] = os.environ.get("AKIT_COMMIT", "unknown")
    return out


def materials() -> list[Atoms]:
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    cu.rattle(0.05, seed=1)
    slab = fcc111("Pt", (3, 3, 4), vacuum=8.0)
    add_adsorbate(slab, "O", 1.2, "fcc")
    add_adsorbate(slab, molecule("CO"), 1.9, "ontop")
    slab.set_constraint(FixAtoms(indices=[a.index for a in slab if a.tag in (3, 4)]))
    slab.rattle(0.03, seed=2)
    nacl = bulk("NaCl", "rocksalt", a=5.64).repeat((2, 2, 2))
    nacl.rattle(0.03, seed=3)
    si = bulk("Si", "diamond", a=5.43)
    si.set_cell(si.cell @ np.array([[1, 0.04, 0], [0, 1, 0.03], [0.02, 0, 1]]), scale_atoms=True)
    si = si.repeat((2, 2, 2))
    si.rattle(0.02, seed=4)
    water = molecule("H2O")
    water.rattle(0.02, seed=5)
    return [cu, slab, nacl, si, water]


def periodic_materials() -> list[Atoms]:
    """``materials()`` without the gas molecule, for models that refuse one in batch."""
    return [atoms for atoms in materials() if atoms.pbc.any()]


def molecules() -> list[Atoms]:
    out = []
    for name, charge, spin in [
        ("H2O", 0, 1), ("OH", -1, 1), ("OH", 0, 2), ("NH3", 0, 1), ("O2", 0, 3), ("CH4", 0, 1),
    ]:
        atoms = molecule(name)
        if name == "NH3":
            atoms += Atoms("H", positions=[atoms.positions[0] + [0, 0, -1.02]])
            charge = 1
        atoms.info.update(charge=charge, spin=spin)
        atoms.rattle(0.02, seed=len(out) + 10)
        out.append(atoms)
    return out


#: (backend, label, keyword arguments, structures, ASE-only extra kwargs)
CONFIGS = {
    "sevennet": [
        ("7net-omni matpes_pbe + D3", {"model": "7net-omni", "modal": "matpes_pbe", "dispersion": True}, materials, {}),
        ("7net-omni mpa", {"model": "7net-omni", "modal": "mpa"}, materials, {}),
        ("7net-omat", {"model": "7net-omat"}, materials, {}),
    ],
    "uma": [
        ("uma-s-1p2p1 omat + D3", {"task": "omat", "dispersion": True}, materials, {"inference_settings": "batch"}),
        ("uma-s-1p2p1 oc20 + D3(zero)", {"task": "oc20", "dispersion": True, "dispersion_damping": "zero"}, materials, {"inference_settings": "batch"}),
        ("uma-s-1p2p1 omol", {"task": "omol"}, molecules, {"inference_settings": "batch"}),
    ],
    "esen": [
        ("esen-sm-conserving-all-omol", {}, molecules, {}),
    ],
    "mattersim": [
        ("MatterSim 1M + D3", {"model": "1M", "dispersion": True}, periodic_materials, {}),
        ("MatterSim 5M", {"model": "5M"}, periodic_materials, {}),
    ],
    "nequip": [
        ("NequIP OAM-L + D3", {"model": "L", "dispersion": True}, materials, {}),
    ],
    "mace": [
        ("MACE-MH-1 omat_pbe + D3", {"model": "mh-1", "dispersion": True}, materials, {"accelerator": "none"}),
        ("MACE-OMOL-0", {"model": "omol-0"}, molecules, {"accelerator": "none"}),
        ("MACE-POLAR-1", {"model": "polar-1-m"}, molecules, {"accelerator": "none"}),
    ],
    "orb": [
        ("OrbMol-v2", {"model": "orbmol-v2"}, molecules, {}),
    ],
}


def _ase_reference(calc, atoms: Atoms) -> dict:
    ref = atoms.copy()
    ref.calc = calc
    out = {
        "energy": float(ref.get_potential_energy()),
        "forces": ref.get_forces(apply_constraint=False),
    }
    if atoms.pbc.any():
        try:
            out["stress"] = ref.get_stress()
        except Exception:  # noqa: BLE001 - some ASE calculators lack stress on slabs
            pass
    return out


def _fd_stress(calc, atoms: Atoms, h: float = 1e-4) -> np.ndarray:
    """(1/V) dE/d(strain) by central differences, xx, yy, zz and xy."""
    volume = atoms.get_volume()
    out = []
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1)):
        energies = []
        for sign in (1, -1):
            eps = np.zeros((3, 3))
            eps[i, j] += sign * h / 2
            eps[j, i] += sign * h / 2
            work = atoms.copy()
            work.set_cell(atoms.cell @ (np.eye(3) + eps), scale_atoms=True)
            work.calc = calc
            energies.append(work.get_potential_energy())
        out.append((energies[0] - energies[1]) / (2 * h) / volume)
    return np.array(out)


def check_config(backend: str, label: str, kwargs: dict, structures, ase_extra: dict, device: str) -> dict:
    record: dict = {"backend": backend, "label": label, "kwargs": kwargs, "checks": [], "failures": []}

    def check(name: str, ok: bool, **values):
        record["checks"].append({"name": name, "ok": bool(ok), **values})
        if not ok:
            record["failures"].append(name)

    atoms_list = structures()
    start = time.perf_counter()
    model = get_batch_calculator(backend, device=device, **kwargs)
    record["batch_load_s"] = time.perf_counter() - start
    record["settings"] = {k: v for k, v in model.settings.items()}
    upstream_model = getattr(getattr(model.base, "predictor", None), "model", None)
    if upstream_model is not None:  # fairchem: the kit's MOLE split (UMA only)
        split = sum(bool(getattr(m, "_kit_split_mole", False)) for m in upstream_model.modules())
        record["mole_split_layers"] = split
        if backend == "uma":
            check("MOLE split bound to the UMA batch model", split > 0, layers=split)
    start = time.perf_counter()
    calc = get_calculator(backend, device=device, **kwargs, **ase_extra)
    record["ase_load_s"] = time.perf_counter() - start

    start = time.perf_counter()
    results = batch_singlepoint(atoms_list, model)
    record["batch_singlepoint_s"] = time.perf_counter() - start
    worst = {"energy": 0.0, "forces": 0.0, "stress": 0.0}
    for index, (atoms, result) in enumerate(zip(atoms_list, results)):
        ref = _ase_reference(calc, atoms)
        de = abs(result.get_potential_energy() - ref["energy"]) / len(atoms)
        df = float(np.abs(result.get_forces(apply_constraint=False) - ref["forces"]).max())
        worst["energy"] = max(worst["energy"], de)
        worst["forces"] = max(worst["forces"], df)
        tol = _energy_tol(ref["energy"], len(atoms))
        check(f"singlepoint[{index}] {atoms.get_chemical_formula()} energy", de < tol, dE_per_atom=de, tol=tol)
        check(f"singlepoint[{index}] {atoms.get_chemical_formula()} forces", df < FORCE_TOL_EV_PER_A, dF=df)
        if "stress" in ref and "stress" in result.calc.results:
            ds = float(np.abs(result.get_stress() - ref["stress"]).max())
            name = f"singlepoint[{index}] {atoms.get_chemical_formula()} stress"
            if ds >= STRESS_TOL_EV_PER_A3 and not atoms.pbc.all():
                # Partial PBC: upstream ASE calculators normalise stress by
                # differing volumes (MACE does). Judge both against the
                # derivative of the ASE energy instead.
                fd = _fd_stress(calc, atoms)
                full = result.get_stress(voigt=False)
                batch_fd = float(np.abs(full.ravel()[[0, 4, 8, 1]] - fd).max())
                ase_full = atoms.copy()
                ase_full.calc = calc
                ase_fd = float(np.abs(ase_full.get_stress(voigt=False).ravel()[[0, 4, 8, 1]] - fd).max())
                check(f"{name} vs finite difference (ASE disagrees)", batch_fd < STRESS_TOL_EV_PER_A3,
                      dS_batch_vs_ase=ds, dS_batch_vs_fd=batch_fd, dS_ase_vs_fd=ase_fd)
            else:
                worst["stress"] = max(worst["stress"], ds)
                check(name, ds < STRESS_TOL_EV_PER_A3, dS=ds)
    record["worst"] = worst

    if getattr(model, "nonperiodic_error", None):
        water = molecule("H2O")
        water.rattle(0.02, seed=5)
        try:
            batch_singlepoint([water], model)
            refused = False
        except ValueError as exc:
            refused = "no periodic axis" in str(exc)
        ase_water = water.copy()
        ase_water.calc = calc
        ase_energy = float(ase_water.get_potential_energy())
        check("molecule refused by batch, computed by ASE", refused and np.isfinite(ase_energy),
              ase_energy=ase_energy)

    start = time.perf_counter()
    relaxed = batch_relax(atoms_list, model, fmax=FMAX, max_steps=500)
    record["batch_relax_s"] = time.perf_counter() - start
    for index, (atoms, result) in enumerate(zip(atoms_list, relaxed)):
        name = f"relax[{index}] {atoms.get_chemical_formula()}"
        check(f"{name} converged", result.info.get("converged") is True)
        if atoms.constraints:
            fixed = atoms.constraints[0].get_indices()
            moved = float(np.abs(result.positions[fixed] - atoms.positions[fixed]).max())
            check(f"{name} FixAtoms held", moved < 1e-5, moved=moved)
        verify = result.copy()
        verify.calc = calc
        fmax_ase = float(np.linalg.norm(verify.get_forces(), axis=1).max())
        check(f"{name} ASE fmax", fmax_ase < FMAX + 0.01, fmax_ase=fmax_ase)

    md_inputs = [atoms_list[0].copy() for _ in range(4)] if atoms_list[0].pbc.all() else atoms_list[:4]
    start = time.perf_counter()
    final = batch_md(md_inputs, model, temperature_K=300, steps=50, timestep_fs=1.0, seed=1)
    record["batch_md_s"] = time.perf_counter() - start
    for index, frame in enumerate(final):
        energy = frame.get_potential_energy()
        temperature = frame.get_temperature()
        check(f"md[{index}] finite", bool(np.isfinite(energy) and np.isfinite(frame.positions).all()), energy=energy)
        check(f"md[{index}] temperature", 0.0 < temperature < 3000.0, temperature=temperature)
    return record


def flash_check(device: str) -> dict:
    """enable_flash='auto' engages FlashTP on both paths and changes nothing physical."""
    from ase_calculator_kit.backends.mlip.sevennet import _uses_flash

    record: dict = {"backend": "sevennet", "label": "FlashTP auto", "checks": [], "failures": []}

    def check(name, ok, **values):
        record["checks"].append({"name": name, "ok": bool(ok), **values})
        if not ok:
            record["failures"].append(name)

    kwargs = {"model": "7net-omni", "modal": "matpes_pbe", "device": device}
    auto = get_calculator("sevennet", **kwargs)
    plain = get_calculator("sevennet", enable_flash=False, **kwargs)
    model = get_batch_calculator("sevennet", **kwargs)
    check("ASE auto uses FlashTP", _uses_flash(auto))
    check("ASE enable_flash=False does not", not _uses_flash(plain))
    check("batch auto uses FlashTP", model.settings["enable_flash"] is True)
    atoms_list = materials()
    results = batch_singlepoint(atoms_list, model)
    for index, (atoms, result) in enumerate(zip(atoms_list, results)):
        ref = _ase_reference(plain, atoms)
        de = abs(result.get_potential_energy() - ref["energy"]) / len(atoms)
        df = float(np.abs(result.get_forces(apply_constraint=False) - ref["forces"]).max())
        check(f"batch FlashTP vs ASE e3nn [{index}] energy", de < ENERGY_TOL_EV_PER_ATOM, dE_per_atom=de)
        check(f"batch FlashTP vs ASE e3nn [{index}] forces", df < FORCE_TOL_EV_PER_A, dF=df)
    return record


def _benchmark_slabs(count: int) -> list[Atoms]:
    rng = np.random.default_rng(0)
    out = []
    metals = ["Pt", "Pd", "Cu", "Ag", "Au", "Ni"]
    for k in range(count):
        metal = metals[k % len(metals)]
        slab = fcc111(metal, (3, 3, 4), vacuum=8.0)
        site = ["ontop", "fcc", "hcp", "bridge"][k % 4]
        adsorbate = ["O", "OH", "CO", "N"][(k // 4) % 4]
        add_adsorbate(slab, molecule(adsorbate) if len(adsorbate) > 1 else adsorbate, 1.6, site)
        slab.set_constraint(FixAtoms(indices=[a.index for a in slab if a.tag in (3, 4)]))
        slab.positions += rng.normal(scale=0.03, size=slab.positions.shape) * (
            ~np.isin(np.arange(len(slab)), slab.constraints[0].get_indices())
        )[:, None]
        out.append(slab)
    return out


class _ModeLog(logging.Handler):
    """Collects the upstream log lines that announce a recompilation or fallback."""

    MARKERS = ("compiled", "Now running with", "cannot serve", "fast path")

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record):
        message = record.getMessage()
        if any(marker in message for marker in self.MARKERS):
            self.lines.append(message)


def benchmark(backend: str, kwargs: dict, ase_extra: dict, device: str, n_single: int, n_relax: int) -> dict:
    import torch

    record: dict = {"backend": backend, "label": f"benchmark {kwargs}", "checks": [], "failures": []}
    model = get_batch_calculator(backend, device=device, **kwargs)
    calc = get_calculator(backend, device=device, **kwargs, **ase_extra)
    slabs = _benchmark_slabs(n_single)
    # Warm-up on several compositions: UMA's Nitro default recompiles and falls
    # back (nitro -> multigpu -> general) at the first new composition, a
    # one-off cost that must not land inside the timed ASE loop.
    mode_log = _ModeLog()
    logging.getLogger().addHandler(mode_log)
    for atoms in slabs[: min(6, len(slabs))]:
        _ase_reference(calc, atoms)
    record["ase_mode_log_warmup"] = list(mode_log.lines)
    mode_log.lines.clear()

    # The first batch call chooses the batch size, which the model then
    # keeps; time it separately from a repeat call.
    torch.cuda.synchronize()
    start = time.perf_counter()
    batch_singlepoint(slabs, model)
    torch.cuda.synchronize()
    record["batch_singlepoint_first_call_s"] = time.perf_counter() - start
    record["batch_plans"] = {str(k): v for k, v in (getattr(model, "_kit_batch_plans", None) or {}).items()}

    start = time.perf_counter()
    for atoms in slabs:
        _ase_reference(calc, atoms)
    torch.cuda.synchronize()
    record["ase_singlepoint_s"] = time.perf_counter() - start
    record["ase_mode_log_timed"] = list(mode_log.lines)
    logging.getLogger().removeHandler(mode_log)
    record["checks"].append({"name": "ASE side warm: no recompilation or fallback while timed",
                             "ok": not record["ase_mode_log_timed"]})
    if record["ase_mode_log_timed"]:
        record["failures"].append("ASE side warm: no recompilation or fallback while timed")
    start = time.perf_counter()
    batch_singlepoint(slabs, model)
    torch.cuda.synchronize()
    record["batch_singlepoint_s"] = time.perf_counter() - start
    record["n_singlepoint"] = n_single

    slabs = _benchmark_slabs(n_relax)
    start = time.perf_counter()
    ase_steps = []
    for atoms in slabs:
        work = atoms.copy()
        work.calc = calc
        opt = FIRE(work, logfile=None)
        opt.run(fmax=FMAX, steps=500)
        ase_steps.append(opt.nsteps)
    torch.cuda.synchronize()
    record["ase_relax_s"] = time.perf_counter() - start
    record["ase_relax_steps_mean"] = float(np.mean(ase_steps))
    start = time.perf_counter()
    relaxed = batch_relax(slabs, model, fmax=FMAX, max_steps=500)
    torch.cuda.synchronize()
    record["batch_relax_s"] = time.perf_counter() - start
    record["n_relax"] = n_relax
    record["batch_relax_converged"] = int(sum(a.info["converged"] for a in relaxed))
    record["speedup_singlepoint"] = record["ase_singlepoint_s"] / record["batch_singlepoint_s"]
    record["speedup_singlepoint_first_call"] = (
        record["ase_singlepoint_s"] / record["batch_singlepoint_first_call_s"]
    )
    record["speedup_relax"] = record["ase_relax_s"] / record["batch_relax_s"]
    record["checks"].append({"name": "benchmark relaxations converged", "ok": record["batch_relax_converged"] == n_relax})
    if record["batch_relax_converged"] != n_relax:
        record["failures"].append("benchmark relaxations converged")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backends", default="")
    parser.add_argument("--flash", action="store_true")
    parser.add_argument("--benchmark", default="")
    parser.add_argument("--n-single", type=int, default=256)
    parser.add_argument("--n-relax", type=int, default=64)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    backends = [b for b in args.backends.split(",") if b]
    if "nequip" in backends and (len(backends) > 1 or args.flash or args.benchmark):
        parser.error("run --backends nequip in a process of its own (it sets torch's default dtype to float64)")

    import torch

    device = args.device
    summary: dict = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": _versions(),
        "records": [],
        "errors": [],
    }

    def run(step, *a):
        try:
            dtype_before = str(torch.get_default_dtype())
            record = step(*a)
            record["default_dtype"] = {"before": dtype_before, "after": str(torch.get_default_dtype())}
            summary["records"].append(record)
            status = "ok" if not record["failures"] else f"FAILED {record['failures']}"
            print(f"[{record['backend']}] {record['label']}: {status}", flush=True)
        except Exception as exc:  # noqa: BLE001 - every config must report
            summary["errors"].append({"step": str(a[:2]), "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"ERROR {a[:2]}: {exc!r}", flush=True)
        finally:
            (args.output / f"summary_{args.tag}.json").write_text(json.dumps(summary, indent=2, default=str))

    for backend in backends:
        for label, kwargs, structures, ase_extra in CONFIGS[backend]:
            run(check_config, backend, label, kwargs, structures, ase_extra, device)
    if args.flash:
        run(flash_check, device)
    for backend in [b for b in args.benchmark.split(",") if b]:
        # The ASE side runs with its own defaults (FlashTP auto, UMA Nitro with
        # its fallbacks): the comparison is with what a script would do today.
        label, kwargs, _, _ = CONFIGS[backend][0]
        run(benchmark, backend, kwargs, {}, device, args.n_single, args.n_relax)

    failed = any(r["failures"] for r in summary["records"]) or summary["errors"]
    print("FAILED" if failed else "ALL CHECKS PASSED", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
