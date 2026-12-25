# Batch mode (torch-sim)

`get_calculator` returns an ASE calculator: one structure per call. When the
work is **many independent structures** — scoring generated candidates,
adsorbate × site relaxations, the same MD protocol on many cells — calling a
GPU model once per structure leaves it mostly idle. Since 0.7.0 the kit can
build the same model as a [torch-sim](https://github.com/TorchSim/torch-sim)
model that evaluates a whole batch per call.

Batch mode does not help **one large system** (a single 2000-atom MD cell
already fills the GPU); keep `get_calculator` there. How much it helps depends
on the model: for 256 single points and 64 relaxations of 37-atom slabs on an
H100 MIG slice, SevenNet + D3 ran 8–10× and 5–7× faster than one ASE call per
structure, and UMA + D3 3.6–5.5× and 2.3–3.6× (the range is the speed of the
CPU driving the ASE loop on different nodes; single points timed on the
second call). The first call finds the batch size while computing and took
1-3 s longer than later calls in these runs
([Validation records](validation-records.md#throughput)).

## Install

Batch mode is the `batch` extra, next to the backend's own extra:

```bash
pip install "ase-calculator-kit[sevennet,batch,dispersion]"
pip install "ase-calculator-kit[all]"        # all co-installable backends, D3 and batch
```

SevenNet's FlashTP kernels are used automatically on CUDA when installed
(`enable_flash="auto"`, the default since 0.7.0). FlashTP is not on PyPI and
cannot be an extra; build it once against the installed torch — see
[SevenNet FlashTP](backends.md#sevennet-flashtp-enable_flash).

torch-sim 0.7 is the version to use (every backend except `orb`).
UMA and eSEN need it: fairchem-core 2.27, which their extras require since 0.7.2,
cannot read torch-sim 0.6, and 2.24-2.26 cannot read 0.7. The kit refuses a
pair that does not match and names the command that updates both.

## Quickstart

```python
from ase_calculator_kit import (
    batch_md, batch_relax, batch_singlepoint, get_batch_calculator,
)

model = get_batch_calculator(
    "sevennet", model="7net-omni", modal="matpes_pbe",
    device="cuda", dispersion=True,
)

# Energies, forces, stresses
results = batch_singlepoint(atoms_list, model)
energies = [atoms.get_potential_energy() for atoms in results]

# Relaxation to fmax (eV/Angstrom), FixAtoms respected
relaxed = batch_relax(atoms_list, model, fmax=0.05, max_steps=1000)
assert all(atoms.info["converged"] for atoms in relaxed)

# Cell relaxation (fully periodic structures)
bulk_relaxed = batch_relax(bulk_list, model, fmax=0.02, relax_cell=True)

# Another optimizer, with its own settings
relaxed = batch_relax(atoms_list, model, optimizer="lbfgs", max_step=0.1)

# The same MD protocol on every structure
final = batch_md(atoms_list, model, temperature_K=300, steps=10_000,
                 timestep_fs=1.0, ensemble="nvt_langevin", seed=0)
```

`get_batch_calculator` takes **the same name and keywords as
`get_calculator`**, with the same validation: `modal="auto"`, UMA tasks and
fine-tunes, MACE heads, and the D3 policy table. Every helper:

- accepts one `Atoms` or a list of any sizes and compositions;
- returns **copies in input order**, each with a `SinglePointCalculator`
  holding energy, forces and — when the structure has a periodic axis and a
  cell volume — stress, with `info`, tags, masses and constraints preserved. A
  NaN from the model stays a NaN; nothing is dropped;
- checks every structure (constraints, charge/spin, structures the model
  refuses) before computing anything;
- chooses the batch size on CUDA (`autobatcher="auto"`) and puts all
  structures in one batch on the CPU (see [Batch size](#batch-size));
- splits inputs by `pbc` (torch-sim batches only equal `pbc`), so gas
  molecules and slabs can be passed together.

### Batch size

The helpers use the largest batch that fits in `max_memory_fraction` of the
GPU memory free (0.7 by default, at most 0.95; a single structure larger than
that still runs, on its own). Sizes double, reading the memory each time,
until the next would pass that cap or the input runs out. The sizes are kept
on the model per `pbc`, so later calls with structures within 25 % of the
measured size (relaxed outputs, the next batch of candidates) are packed at
once. Every call reads the free memory at its start: when another model or
process has taken some since, the largest measured size that still fits is
used, and the full size returns once the memory does.

Speed does not enter the choice. The GPU is nearly busy from about 32 slabs
on, so more structures gain little, but the largest batch was also the fastest
for SevenNet, MACE and MatterSim on an H100 MIG slice. UMA was up to 3 %
slower at the largest size than at its best one for 38-atom slabs, and 13 %
for 2048 ethanol molecules; pass a smaller `max_memory_fraction` if that
matters. Version 0.7.0 timed the sizes and stopped when a larger one was not
faster; delays on a busy node could end that at a few structures per batch
([Validation records](validation-records.md#071-batch-size-tsubame4-h100)).

- `batch_singlepoint` finds the size while computing: the structures, largest
  first, run in batches of 1, 1, 2, 4, ..., every result is kept, and the rest is
  packed at the largest size that fitted. Finding the size therefore costs
  only the small batches at the start, and the calculation starts at once.
  When the input runs out before the search ends, the next call carries on
  from there, so repeated calls on the same input settle within two or three
  calls (five structures: 1 + 1 + 2 + 1, then 4 + 1, then one batch of five).
  The model is called directly; going through `ts.static` recomputed torch-sim's memory
  metric on the GPU at every call, which cost as much as SevenNet's forward
  pass.
- `batch_relax` and `batch_md` need the size before they start, so without a
  stored plan they first run copies of the largest structure in batches of 1,
  2, 4, ... (a few seconds; about 13 s for UMA); a single-point call on the same structures
  beforehand makes this unnecessary. `batch_relax` then refills the batch as
  structures converge (torch-sim's `InFlightAutoBatcher` under the chosen
  size), so slow structures do not hold up the rest; `batch_md` packs once,
  since every structure runs the same number of steps.

`autobatcher=False` runs everything as one batch; a torch-sim
`BinningAutoBatcher` / `InFlightAutoBatcher` you built is used as it is.

### Optimizers

`batch_relax(optimizer=...)` takes torch-sim's optimizers; extra keywords are
that optimizer's settings and reach torch-sim's init or step function by name
(`ts.optimize` itself passes them to the step only, so e.g. BFGS's `max_step`
would raise there).

| `optimizer=` | Method | Settings (defaults) |
|---|---|---|
| `"fire"` (default) | FIRE with ASE's update (`fire_flavor="ase_fire"`) and ASE's defaults | `dt_start` (0.1), `dt_max` (1.0), `max_step` (0.2 Å), `n_min`, `f_inc`, `f_dec`, `alpha_start`, `f_alpha` |
| `"lbfgs"` | L-BFGS | `max_history` (20), `max_step` (0.2 Å), `step_size`, `alpha`, `curvature_eps` |
| `"bfgs"` | BFGS with a dense 3N×3N Hessian per structure | `max_step` (0.2 Å), `alpha` (70) |
| `"gradient_descent"` | Steepest descent, for comparisons | `pos_lr`, `cell_lr` |

All four keep `FixAtoms` atoms in place (`tests/test_batch_torchsim.py`); the
GPU validation ran FIRE. An unknown setting raises `TypeError` listing the
accepted ones.

## Using torch-sim directly

The returned model is a torch-sim `ModelInterface`, so it plugs into
`ts.static`, `ts.optimize` and `ts.integrate`. Build the state with
`to_batch_state` rather than passing `atoms_list` straight in:

```python
import torch_sim as ts
from ase_calculator_kit import get_batch_calculator, to_batch_state

model = get_batch_calculator("sevennet", modal="matpes_pbe", dispersion=True)
state = to_batch_state(atoms_list, model)          # one pbc per state
final = ts.optimize(
    system=state, model=model, optimizer=ts.Optimizer.fire,
    convergence_fn=ts.generate_force_convergence_fn(force_tol=0.05),
    autobatcher=True,
)
relaxed = final.to_atoms()
```

`autobatcher=True` there runs torch-sim's own memory probe, which grows the
batch until the GPU runs out of memory or 500 000 atoms are reached (18 minutes
for five UMA structures on an H100 MIG slice) and runs two or three times per
`ts.optimize` call; the `batch_*` helpers choose the size in seconds instead.

Passing `atoms_list` to `ts.optimize` directly gets three things silently
wrong (torch-sim 0.6.2 and 0.7.0):

| What | Plain torch-sim | `to_batch_state` / `batch_*` |
|---|---|---|
| ASE `FixAtoms` | dropped — fixed layers move | carried over; any other ASE constraint is an error |
| Convergence | energy change < 1e-3 eV by default | largest force < `fmax` (`batch_relax`) |
| `atoms.info` charge/spin | not read; fairchem/MACE then compute a neutral system | read and validated per structure |

The kit's model refuses to evaluate a molecular model (UMA/eSEN `omol`,
MACE-OMOL/POLAR, OrbMol) on a state without charge and spin, so the third row
fails loudly instead of returning plausible numbers. `final.to_atoms()` keeps
only positions, cell and numbers; the `batch_*` helpers keep everything.

## Backends

| Backend | Batch | Notes |
|---|:--:|---|
| `sevennet` | ✅ | sevenn's `SevenNetModel`; FlashTP auto on CUDA |
| `uma`, `fairchem` | ✅ | fairchem's `FairChemModel`, always the FP32 `"batch"` preset (Nitro assumes one fixed system); `inference_settings=` is refused; MOLE layers split per system by the kit (below) |
| `esen` | ✅ | OMol25 checkpoints; charge and spin required |
| `mattersim` | ✅ | MatterSim's `TorchSimWrapper`; structures with no periodic axis are refused (below) |
| `nequip` | ✅ | `NequIPTorchSimCalc` from the same pinned OAM package |
| `mace` | ✅ | mace-torch's `MaceTorchSimModel`, in the MACE environment; `accelerator` is `"none"` (default), `"cueq"` or `"oeq"` |
| `orb` | ✅ | OrbMol-v2, Python 3.12; installs with torch-sim **0.6.0** (see below) |
| `chgnet`, `tensornet`, `matgl-chgnet` | ❌ | upstream ships no torch-sim interface: `BatchNotSupportedError` |
| `vasp`, `qe`, `cp2k`, `pyscf`, `gpu4pyscf` | ❌ | DFT runs one structure at a time: `BatchNotSupportedError` |

`orb-models` 0.7.0 pins `nvalchemi-toolkit-ops<0.4`, and torch-sim 0.6.1+
requires `>=0.4`. The `batch` extra therefore still admits torch-sim 0.6.0, and
`pip install "ase-calculator-kit[orb,batch]"` resolves to it. torch-sim 0.6.0's
memory probe recognises only PyTorch's "CUDA out of memory", so with OrbMol a
plain `ts.optimize(..., autobatcher=True)` can stop on Warp's
"Failed to allocate" instead of backing off. The `batch_*` helpers handle both
messages; with torch-sim directly, pass
`ts.InFlightAutoBatcher(model=model, oom_error_message=["CUDA out of memory", "Failed to allocate"])`.

MatterSim's batch model refuses gas-phase molecules (`pbc=False`).
mattersim 1.2.5's torch-sim wrapper builds their placeholder box itself, and
for a rattled `molecule("H2O")` it returned a NaN energy where the ASE path
returns a number. Compute such molecules with `get_calculator("mattersim")`.

MatterSim relaxations of slabs with an adsorbate can fail too: 11-19 % of CO on
Pt(111) ended with NaN positions under L-BFGS and about 30 % under FIRE, while
the bare slab never did and the ASE path relaxed the same structures normally.
The cause is not known. Such a structure has `info["converged"]` False since
0.7.1 (0.7.0 said True, because its forces read zero); relax it again with
`get_calculator("mattersim")`.

UMA's batch model runs fairchem's mixture-of-linear-experts layers unmerged.
Upstream cuts every system out of the batch with a slice whose backward pass
allocates the whole block of edges again, so UMA got slower per structure as
the batch grew (18 ms at 8 slabs, 35 ms at 64, 37 ms at 256). The kit binds a
`torch.split` version of the same layer to its own UMA batch model only: the
same weights and arithmetic per system, and 13 ms per slab from 32 up to 256.
Its results differ from upstream's as much as upstream's differ from a rerun
of themselves (forces: up to 1.2e-3 against 9.2e-4 eV/Å; GPU scatter-adds are
not deterministic). It applies to
fairchem-core 2.24.0 and 2.27.0, whose source it checks; any other version keeps
upstream's layer and warns.

`device="mps"` is refused in batch mode until a batch run on Apple Silicon has
been measured (see [Devices](devices.md)).

### NequIP and other models in one process

Loading a NequIP model, in batch or ASE mode, sets torch's default dtype to
float64 for the rest of the Python process (nequip 0.18). Models built after
it can then fail: SevenNet's ASE calculator and UMA's Nitro path raised
`both inputs should have same dtype`. SevenNet's batch model was unaffected.
When comparing models, run NequIP in a process of its own (as the GPU
validation does); building it last was not measured.

## Dispersion

`dispersion=True` adds **the same correction as `get_calculator`**: torch-dftd's
D3 with the same parameters, float32, PFP's 14 Angstrom cutoff and polynomial
smoothing by default, BJ or zero damping. The batch version evaluates the whole
batch in one call and builds its neighbour list on the GPU with torch-sim; the
ASE version builds it per structure on the CPU. Both enumerate the same pairs,
so results agree to float32 round-off (`tests/test_batch_torchsim.py` pins
this against `TorchDFTD3Calculator`). torch-sim's own `D3DispersionModel` and
sevenn's `SevenNetD3Model` use a ~50 Angstrom hard cutoff, i.e. a different
quantity, and are not used.

## Charge and spin

For molecular models every structure needs integer `atoms.info["charge"]` and
`atoms.info["spin"]` (multiplicity 2S+1), as in ASE mode. MACE-POLAR also reads
`atoms.info["external_field"]` (V/Angstrom; zero when absent). Inconsistent
electron counts are refused before anything is evaluated.

## What batch numbers are comparable to

- SevenNet, MatterSim, NequIP, MACE, Orb: the ASE calculator with the same
  arguments, to float32 round-off.
- One exception, in ASE mode rather than batch mode: mace-torch's ASE
  `MACECalculator` returns a wrong stress for a cell that is periodic in only
  some directions (a slab, `pbc=(True, True, False)`). Batch mode agrees with
  the finite-difference stress there; see
  [Known upstream quirks](../AGENTS.md#known-upstream-quirks).
- UMA/eSEN: `get_calculator(..., inference_settings="batch")`. The ASE default
  (Nitro, TF32) differs at the reduced-precision level.

Measured agreement and timings are in [Validation records](validation-records.md#070-batch-mode-tsubame4-h100).
