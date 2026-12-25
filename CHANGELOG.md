# Changelog

## 0.7.2

Batch mode runs on torch-sim 0.7 (release preparation: 2026-12-25).

- **The `batch` and `all` extras admit torch-sim 0.7** (`>=0.6,<0.8`), and new
  installations get 0.7.0. Update an existing one with
  `pip install -U "ase-calculator-kit[all]" "torch-sim-atomistic>=0.7,<0.8"`.
  orb-models still needs 0.6.0. torch-sim 0.8 removes arguments the helpers use and stays
  outside the range.
- **UMA and eSEN batches work with fairchem-core 2.27.** It needs torch-sim 0.7,
  but its default install does not say so: with 0.6 every batch stopped on an
  `AssertionError` without a message. fairchem-core 2.24-2.26 need 0.6 in turn.
  The `uma`, `esen` and `all` extras therefore require `fairchem-core>=2.27,<3`
  (`constraints.txt` pins 2.27.0 with torch-sim 0.7.0), and a pair that cannot
  work is refused with the command that fixes it.
- **UMA calculators work again with fairchem-core 2.27.** It raises where earlier
  versions changed to another mode: on the CPU, on GPUs without Nitro, for a
  checkpoint other than `uma-s-1p2p1`, and when one calculator meets another
  composition, charge or spin (a slab, then the slab with an adsorbate).
  `get_calculator("uma")` stopped there. The kit now warns and changes to
  `"multigpu"` where Nitro cannot run, and to `"batch"` for another system. 2.27
  also renamed its modes; the kit's names keep their meaning, and
  `"high-precision"` stays the FP32 model without Nitro.
- With fairchem-core 2.27, Nitro runs on whole H100, A100, H200, GB200 and GB300
  GPUs only. MIG slices, where 2.24 ran it, use `"multigpu"`.
- The faster UMA layers for large batches also apply to fairchem-core 2.27.0,
  whose source for them is the same as in 2.24.0.
- **NequIP works with torch-sim 0.7.** torch-sim now stores the periodic flags
  per structure, which nequip up to 0.19.2 cannot read. The kit hands it the
  single set it expects, and refuses a batch that mixes different flags; the
  `batch_*` helpers never build one.
- **torch-sim 0.7 fixes its L-BFGS.** 0.6 used history from regions of negative
  curvature and could step uphill, so `batch_relax(optimizer="lbfgs")` may take
  another path and end in another minimum than before. Energies, forces and
  stresses of a given structure are unchanged.

## 0.7.1

The batch helpers use the largest batch that fits in memory, and NaN positions
no longer count as converged (release preparation: 2026-12-25).

- **Batches no longer stop at a few structures on a busy node.** 0.7.0 timed
  each batch size and stopped when a doubling was not 3 % faster. A call of
  40-90 ms can lose as much again to other jobs on the node, so relaxations
  could settle at 16, 4 or 1 structures where 128 fitted, and stay there for
  every later call. The size is now chosen from memory alone: it doubles until
  the next would pass `max_memory_fraction` (still 0.7) of the free GPU memory.
- This was also the fastest size for SevenNet, MACE and MatterSim. UMA is up to
  3 % slower than at its best size on slabs and 13 % on 2048 ethanol
  molecules; a smaller `max_memory_fraction` gives smaller batches.
- Each size after the first runs once instead of twice or more when measuring.
  For UMA, which fits 512 slabs of 38 atoms, that measurement took about 13 s
  before a relaxation.
- **`batch_relax` no longer reports NaN positions as converged.** MatterSim ended
  some relaxations of CO on Pt(111) with NaN positions and zero forces, which
  passed the force test; `info["converged"]` is now False for them. The NaN
  itself is not fixed: relax such structures with `get_calculator("mattersim")`
  ([Batch mode](docs/batch.md)). Results of 0.7.0 with MatterSim should be
  checked for NaN positions. SevenNet, MACE and UMA relaxations stayed finite.
- No change to the API, the models or the energies, forces and stresses beyond
  the usual batch-to-batch rounding.

## 0.7.0

Batched energies, relaxations and MD on torch-sim; SevenNet uses FlashTP
automatically (release preparation: 2026-12-04).

- **`get_batch_calculator(name, **kwargs)`** builds the backend's own torch-sim
  model from the same name and keywords as `get_calculator`, with the same
  checks (SevenNet `modal="auto"`, UMA tasks and fine-tunes, MACE heads, the D3
  policy table), all run before torch-sim is imported. Supported: `sevennet`,
  `uma`/`fairchem` (fairchem's FP32 `"batch"` preset; `inference_settings=` is
  refused), `esen`, `mattersim`, `nequip`, `mace` (in the MACE environment;
  `accelerator` `"none"`/`"cueq"`/`"oeq"`) and `orb`. CHGNet, MatGL and the DFT
  backends raise the new `BatchNotSupportedError` with the reason.
- **`batch_singlepoint`, `batch_relax`, `batch_md` and `to_batch_state`** take and
  return ASE `Atoms`: copies in input order with a `SinglePointCalculator`
  (energy, forces, stress for periodic structures; NaN kept as NaN) and `info`,
  tags, masses and constraints kept. Every structure is checked before the first
  group is computed. They carry `FixAtoms` into torch-sim and refuse any other ASE
  constraint, read and validate `atoms.info` charge/multiplicity for molecular
  models, converge relaxations on `fmax` (`info["converged"]` per structure;
  `optimizer="fire"` by default, or `"lbfgs"`/`"bfgs"`/`"gradient_descent"`, with
  each setting routed to torch-sim's init or step function by name),
  relax cells through torch-sim's Frechet filter, split inputs by `pbc`, and
  size batches to GPU memory on CUDA. Plain `ts.optimize(system=atoms_list)`
  drops FixAtoms and `atoms.info` and converges on energy (torch-sim 0.6.2).
- The returned model refuses a molecular state without charge and spin; fairchem's
  and MACE's torch-sim interfaces would otherwise compute a neutral system.
- **The helpers choose the batch size for speed, under a memory cap.** They take
  the largest batch within 2 % of the fastest (closer than one timing can tell
  apart; a clearly slower size is never taken), among sizes whose measured
  memory stayed under `max_memory_fraction` (new keyword, default 0.7) of the
  GPU memory free at the start of each call, doubling the size until a doubling
  gains less than 3 %. `batch_singlepoint` measures the size on the input
  itself: the structures, largest first, run in batches of 1, 1, 2, 2, 4, 4, ...
  and every result is kept, so the calculation starts at once and nothing is
  computed twice; one size that is not faster is forgiven there. A remainder too
  short to time the next size runs as one batch when it fits, and repeated calls
  on the same input settle within two or three calls. `batch_relax` and
  `batch_md` time copies of the largest structure first (a few seconds) unless a
  plan is stored. torch-sim's own probe grows to out-of-memory or 500 000 atoms
  (five UMA structures: 1083 s on an H100 MIG slice) and `ts.optimize` runs it
  two or three times per call. Plans are kept on the model per `pbc` and reused
  for structures within 25 % of the measured size, at the fastest measured size
  that fits the memory free at the start of that call, so another model loaded
  on the same GPU beforehand shrinks the batch. Single points call the model
  directly instead of `ts.static`, whose per-call memory metric on the GPU cost
  as much as SevenNet's forward pass; relaxations refill the batch as structures
  converge. Warp's "Failed to allocate" counts as out of memory, which torch-sim
  0.6.0 (the version `[orb,batch]` gets) does not.
- **UMA batch mode no longer slows down per structure as the batch grows.**
  fairchem's MOLE layers cut each system out of the batch with a slice whose
  backward allocates the whole checkpoint block again (UMA: 18 ms per slab at
  8, 37 ms at 256). The kit binds a `torch.split` version to its own UMA batch
  model's layers: same weights and arithmetic, 13 ms per slab from 32 to 256,
  and differences from upstream of the size of upstream's own rerun-to-rerun
  scatter (forces: 1.2e-3 against 9.2e-4 eV/Å). Only the audited fairchem-core 2.24.0 source is changed; any other
  version keeps upstream's layer and warns. 256 UMA + D3 single points now
  take 3.5 s in batch mode (9.5 s before; ASE loop 12.8–19.4 s).
- MatterSim's batch model refuses structures with no periodic axis: mattersim
  1.2.5's torch-sim wrapper returned a NaN energy for a rattled water molecule.
  Use `get_calculator("mattersim")` for gas-phase molecules.
- Documented: loading a NequIP model sets torch's default dtype to float64 for
  the rest of the process (ASE and batch), which breaks a SevenNet ASE
  calculator or UMA Nitro created afterwards.
- **Batch `dispersion=True` is the ASE path's D3**: torch-dftd's `DFTD3Module`
  with the same parameters (float32, 14 Å, polynomial smoothing, BJ/zero) on the
  whole batch, with torch-sim's GPU neighbour list. It matches
  `TorchDFTD3Calculator` to float32 round-off (unit-tested); torch-sim's and
  sevenn's batched D3 (≈50 Å hard cutoff) are deliberately not used.
- **SevenNet `enable_flash` now defaults to `"auto"`** in `get_calculator` and
  `get_batch_calculator`: FlashTP when the device is CUDA, `flashTP_e3nn` is
  importable and neither cueq nor oeq is requested; plain e3nn otherwise, with
  one warning on CUDA without FlashTP. `True` keeps 0.6.2's strict checks.
  FlashTP still cannot be an extra (not on PyPI, no wheels, built against the
  local torch/CUDA); the docs give the one-line build.
- New `batch` extra, `torch-sim-atomistic>=0.6,<0.7`, also in `all`; pinned to
  0.6.2 in `constraints.txt`. `[orb,batch]` resolves to torch-sim 0.6.0 because
  orb-models 0.7.0 pins `nvalchemi-toolkit-ops<0.4`; CI checks that.
  `device="mps"` is refused in batch mode until measured.
- Docs: `docs/batch.md`; README, API, backends (FlashTP), devices and the
  Japanese guide updated. Tests: `tests/test_batch_factory.py` (no torch),
  `tests/test_batch_torchsim.py` (torch-sim, no weights; skipped in CI),
  `tests/test_fairchem_mole.py` (the MOLE split against a re-implementation of
  upstream's loop, values and gradients),
  `tests/gpu/tsubame_validation_070_batch.py` (GPU parity and timings) and
  `tests/gpu/tsubame_profile_070_batch.py` (where the time goes). The scripts
  for GPU nodes moved from `tests/` to `tests/gpu/`.

## 0.6.4

Add fairchem-core 2.24's two UMA fine-tunes (release preparation: 2026-10-30).

- `get_calculator("uma", model="uma-s-1p2p1-ft-r2scan")` (r²SCAN, `omat` only,
  trained on MAD-1.6, not spin-polarized) and `model="uma-s-1p2p1-ft-d4rev"`
  (ωB97M-D4rev, `omol` only, ~4M relabelled OMol25 structures). Both run on UMA
  Nitro by default.
- `task` now defaults to `"auto"`: `"omat"` for the multi-task checkpoints, as
  before, and a fine-tune's only task otherwise. Any other task on a fine-tune
  raises `ValueError` before the download.
- **The D3 policy is keyed by the fine-tune's model name, not its task.**
  `dispersion=True` on `ft-r2scan` adds D3(BJ) with r²SCAN parameters (fairchem's
  recommendation), not the PBE ones `omat` selects on `uma-s-1p2p1`; on
  `ft-d4rev` it raises `DispersionError`, since D4rev is in the reference data.
  `dispersion.py` and `docs/models.md` each gain the two rows.
- `ft-d4rev` requires explicit charge and multiplicity, like the `omol` task.
- Unit tests for task selection, refusal and the D3 key; CPU slow cases for both
  fine-tunes (passed on Mac CPU with fairchem-core 2.24.0, including r²SCAN D3).
- Measured on TSUBAME4 (H100 MIG 4g.47gb, fairchem-core 2.24.0,
  `tests/tsubame_validation_064_finetunes.py`): both fine-tunes ran
  `UMANitroModel` with the default settings and agreed with `high-precision`
  to at most 0.30 meV/atom (force rmse ≤ 0.0007 eV/Å) on fcc Cu (`ft-r2scan`,
  3.9 vs 13.1 ms/step), ethanol and the OH radical (`ft-d4rev`). On the Cu cell
  `dispersion=True` added −7.3053 eV, the r²SCAN D3(BJ) term (PBE's is
  −15.7485 eV).

## 0.6.3

Make UMA Nitro the default UMA inference mode (release preparation: 2026-10-23).

- **The `uma` backend now defaults to `inference_settings="nitro"`**, fairchem-core
  2.24's standalone UMA Nitro model for `uma-s-1p2p1` (fused Triton/CuTe kernels
  and CUDA graphs, one system per call, CUDA capability 8.x+). Where Nitro cannot
  run (another checkpoint, CPU, older GPU, a change of composition, task, charge
  or spin) fairchem warns and falls back to `multigpu`, then to the unmerged
  model. **Nitro computes in TF32: UMA numbers from the default differ from
  0.6.2's FP32 default. For comparisons between models and for Hessians, pass
  `inference_settings="high-precision"`** (FP32 merge_mole + compile).
- Accept fairchem-core 2.24's preset names `nitro`, `default` (its alias of
  nitro), `multigpu`, `high-precision`, `batch` and `traineval`, still checked
  before the checkpoint download. **`turbo` was removed upstream and now raises
  `ValueError`**, pointing to `nitro` for single-GPU MD or `multigpu` (turbo's
  former settings) for multi-worker inference.
- Require `fairchem-core>=2.24,<3` in the `uma`, `esen` and `all` extras and pin
  2.24.0 in `constraints.txt`. It brings `torch~=2.13.0` and, on Linux,
  `nvidia-cutlass-dsl==4.7.1` and `cuda-python>=12.8`. eSEN keeps `"batch"`.
- The CPU slow suite runs `uma-omat` on the default (exercising the fallback)
  and on `high-precision` instead of the removed `turbo`.
- Measured on TSUBAME4 (H100 MIG 3g.47gb, fairchem-core 2.24.0, torch 2.13.0+cu130,
  `tests/tsubame_validation_063_nitro.py`; rattled fcc Cu, `omat`): the default
  ran `UMANitroModel` at 5.4 ms/step for 27 atoms and 31.4 ms for 512, against
  21.8 / 96.6 ms for `high-precision` and 13.3 / 41.7 ms for `multigpu`
  (steady state; `multigpu` varied to 26.9 ms in a run on another GPU). Against
  FP32, Nitro moved energies by at most 0.15 meV/atom (force rmse 0.0004 eV/Å),
  the same as `multigpu`. A vacancy kept Nitro; a Cu→Ni substitution fell back
  and still answered. Mac CPU slow suite (UMA cases) passed with 2.24.0.

## 0.6.2

Make SevenNet's FlashTP acceleration a checked option (release preparation: 2026-10-15).

- `enable_flash=True` is validated before the model loads: a missing
  `flashTP_e3nn` raises `MissingDependencyError` naming the git install command
  (FlashTP is not on PyPI), a non-CUDA device raises `ValueError`, and so does
  combining it with `enable_cueq` / `enable_oeq`.
- After loading, the model must contain FlashTP's fused convolution layers;
  sevenn otherwise only warns and falls back to e3nn, which used to return a
  slow calculator that claimed to be fast. That case now raises `RuntimeError`.
- FlashTP composes with `dispersion=True` (the D3 term is unchanged).
- Add `tests/tsubame_validation_062_flash.py`, an H100 check comparing FlashTP
  and e3nn energies/forces on a 309-atom Pt/Co particle with an O/OH overlayer.
  Measured on TSUBAME4 (H100 MIG 4g.47gb, sevenn 0.13.0, torch 2.11.0+cu128,
  FlashTP v0.1.1 built for sm_90; 369 atoms, `7net-omni`/`matpes_pbe`):
  identical energies (|ΔE| < 2e-11 eV/atom), max |ΔF| = 1.2e-6 eV/Å, and a
  force call 5.1× faster than e3nn (4.1× with D3(BJ), whose CPU-side setup is
  unchanged).

## 0.6.1

Add the config-only ASE CP2K DFT backend (release preparation: 2026-10-14).

- Require explicit command/data directory and XC, basis, pseudopotential and
  cutoff (eV), with null delegation to input templates. Reject auto potentials,
  unknown YAML/parameter keys and missing data files before starting the shell.
- Resolve data paths and run directory absolutely; preserve merged config and
  template text through the existing resolved-config option.
- Keep electronic state YAML-only: validate optional atoms.info charge/spin
  against charge/multiplicity before cached results or calculations. Open-shell
  multiplicity enables UKS unless explicitly disabled, which raises.
- Check for cp2k_shell on ASE < 3.29.0; the inspected PyPI 3.29.0 source removes
  the command-name assert. Keep the ASE dependency range and tested pin unchanged.
- Start the shell inside `directory` with a bare `GLOBAL/PROJECT cp2k`: CP2K aborts
  on string keywords over 80 characters, which an absolute PROJECT path exceeds.
- Add H2/slab templates and document shell lifecycle, energy/free_energy aliasing,
  disabled-stress limitations and explicit partial-PBC Poisson settings.
- Add shell-free unit coverage and an opt-in real H2 slow test. Numerical CP2K
  H2 (PBE, DZVP-MOLOPT-SR-GTH, 400 Ry) verified on TSUBAME with CP2K 2026.2
  (fork 6da3615c3f): -1.161622 Ha with ASE 3.28.0 (cp2k_shell) and 3.29.0 (`-s`).

## 0.6.0

Fix molecular input caches and expose advanced upstream PySCF/GPU4PySCF controls.

- OrbMol detects charge/multiplicity changes at unchanged coordinates.
  MACE-POLAR detects list/NumPy field replacement and in-place updates.
  NumPy integers are normalized on a computation copy. **Recalculate results
  obtained by sharing an older Orb calculator across electronic-state changes.**
- Add CDIIS/Newton selection, explicit initial guesses and convergence controls.
  Unsupported or ignored settings raise instead of silently doing nothing.
- Add opt-in projected-density reuse and SCF checkpoint restart. Checkpoints
  store completed-iteration orbitals atomically and validate basis/ECP contents,
  electron counts and physical settings. Unconverged restart needs explicit consent.
- Keep failure diagnostics separate from valid ASE results. Record final orbital
  gradients, S², Mulliken spin populations, energy components, effective settings,
  resource dimensions and initial-guess provenance. Optional JSONL streams per iteration.
- Add D3zero and explicit dispersion-functional suffixes, plus PCM/COSMO cavity
  controls with Angstrom input and recorded effective radii.
- Add `get_hessian(atoms)` returning `(3N, 3N)` in eV/Angstrom². SCF retention is
  opt-in; Hessian also works after a force calculation with retention disabled.
  DF auxiliary response uses upstream integer levels 0/1/2, with 2 the full response.
  D3/D4 and SMD retain and document upstream finite-difference correction terms.
- Preserve the default `density_fit: false` on both CPU/GPU and
  `reuse_density: false`. No implicit device/solver fallback or optimizer restart.
- Split the README into installation, API, backend, molecular, dispersion,
  device and validation guides under `docs/`. Correct examples and retain
  prior validation provenance. See the reviewed validation record for numerical
  limits, including upstream CPU/GPU grid-response differences in Hessians.

## 0.5.10

Fixes silent input loss, electronic-state defaults, and redundant SCF work;
adds the dedicated MACE-OMOL-0 route and public MACE-POLAR-1 names.

- VASP/QE reject unknown config/profile keys; QE also validates calculation
  keys against ASE before writing inputs or resolved configs.
- UMA/eSEN omol and MACE OMOL/Polar require explicit, consistent charge and
  multiplicity. Missing values no longer become neutral singlets.
- PySCF energy followed by forces reuses one converged SCF. Geometry/state
  changes, reset and failures invalidate it and release its log stream.
- Slow tests classify transport/auth failures by exception type. Model
  incompatibilities and missing checkpoint files fail instead of being skipped
  because their messages contain words such as "checkpoint" or "resolve".
- The PySCF example validates inputs before claiming output, records backend
  setup/calculation failures as JSON, and preserves existing results on retry.
- `model="MACE-OMOL-0"` (`omol-0`) calls mace_omol with its extra-large checkpoint.
  `model="MACE-POLAR-1"` selects medium; explicit S/M/L names also work. Both
  use the separate MACE environment and refuse additional D3.

## 0.5.9

Adds molecular PySCF and GPU4PySCF through the existing config-only DFT factory.

- **`pyscf` and `gpu4pyscf`** expose upstream HF/DFT energies and analytic forces
  in ASE units, with charge and spin/multiplicity from YAML or atoms.info, basis/ECP, density
  fitting, grids, and convergence settings. Periodic inputs are rejected.
- **omegaB97M-V/def2-TZVPD + VV10**, PBE-D3(BJ)/D4, SMD and PCM are supported;
  VV10 plus D3/D4 is rejected. GPU requests never silently fall back to CPU.
- **Electronic-state disagreement raises** before calculation or cached results;
  changing atoms.info charge/multiplicity alone triggers recalculation.
- **eSEN OMol25** is available as `esen`, defaulting to the small conserving
  model with both direct-force variants selectable. It uses the existing
  fairchem dependency and refuses additional dispersion.
- **Molecular DFT optional dependencies remain separate from `all`.** The CUDA 12 extra uses
  a tested CuPy 13.4.1/cuTENSOR 2.2.0 pair on Linux x86_64, Python 3.12/3.13.
  CPU PySCF is independent of CUDA. Unsupported dependency combinations fail
  explicitly instead of silently omitting the backend.
- **XYZ single-point and ASE optimization example** saves JSON metadata, NPZ
  energies/forces and final XYZ, with nonzero exit status on SCF/optimization
  failure. Five YAML examples cover gas phase, solvent, dispersion and Ru ECP.
- **Small validation scope:** five focused new unit cases plus existing tests/lint,
  and actual CPU/GPU energy/force comparisons on TSUBAME4. See
  [validation and limitations](docs/pyscf.md). All three eSEN models were also
  checked on Apple Silicon CPU, including electronic-state changes for the
  conserving model. No benchmark framework or
  periodic/stress support is introduced.

## 0.5.8

Makes UMA's inference presets selectable, which they were not.

- **`get_calculator("uma", inference_settings=...)`** now reaches fairchem's
  `get_predict_unit()`. It could not before: `**kwargs` went to
  `FAIRChemCalculator`, which takes only `predict_unit`, `task_name` and a
  deprecated `seed`, so the argument came back as a `TypeError` and the preset
  was unreachable from this package at all. Accepts `"default"` (unchanged
  behavior), `"turbo"`, `"batch"`, `"traineval"`, or a `fairchem.core`
  `InferenceSettings` object for settings the four names do not cover.
- **The default stays `"default"`, and that is already the MD fast path.** Since
  fairchem-core 2.22 `"default"` merges the MOLE experts and compiles the model;
  `"turbo"` is the same path with TF32 on top, not the switch that enables
  compilation.
- **`"turbo"` is worth about 5 %, for an error the size of a model difference.**
  Measured on an H100 (MIG 4g.47gb), 27-atom fcc Cu, `task="omat"`, twelve
  frames of one system: 12.8 ms per step against `"default"`'s 13.5 ms, with the
  energy moved by 3.69 meV — 0.137 meV/atom. OrbMol-v2 and UMA differ by
  0.08–0.8 meV/atom on small molecules, so enabling TF32 by default would put a
  numerical artefact where a model difference belongs. It stays opt-in, as it is
  in fairchem. On CPU it changes nothing.
- **The fast path itself costs no accuracy.** `"batch"`, which uses neither
  merge nor compile, landed within 0.005 meV of `"default"` on the same frames,
  at 4x the per-step cost and 0.38 s rather than 59.4 s to the first result.
- **`examples/run_all_models.py` and the slow UMA test cases now pass
  `inference_settings="batch"`.** `merge_mole` assumes fixed composition, task,
  charge and spin; a loop over different structures breaks that contract, and
  fairchem falls back after paying for a merge and a compile. On CPU that was
  18.8 s per single point against 2.6 s.
- A misspelled preset raises `ValueError` listing the four, before the
  checkpoint is downloaded. fairchem checks the name with a bare `assert`,
  which `python -O` strips.

## 0.5.7

Adds OrbMol-v2, and fixes axis-specific PBC in the MatGL backends.

- **`get_calculator("orb")` loads OrbMol-v2**, Orbital Materials' molecular
  potential with learnable electrostatics: a latent per-atom charge head
  constrained to the system's total charge, plus a long-range Coulomb term —
  a bare 1/r sum for isolated systems, particle mesh Ewald for periodic ones.
  Trained on OMol25 and OPoly26 at ωB97M-V/def2-TZVPD, the same reference level
  as UMA's `omol` task. `precision=` and `compile=` are exposed; energy, forces
  and stress all come from autograd. Install it with the new `orb` extra.
- **Charge and spin are required, and upstream enforces it.**
  `atoms.info["charge"]` and `atoms.info["spin"]` must both be set;
  `ORBCalculator` raises when either is missing rather than substituting a
  neutral closed-shell system the way UMA's `omol` head and MACE-Polar do.
- **`dispersion=True` is refused.** ωB97M-V already carries the nonlocal VV10
  term, so OrbMol-v2 joins the always-refused tier in `docs/models.md`.
- **Only `model="orbmol-v2"` is accepted.** orb-models' registry also holds the
  Orb-v3 OMat/MPA models, Orb-v2 and OrbMol-v1; each is a different reference
  level, so an unsupported name raises `ValueError` instead of computing at an
  undocumented level of theory.
- **A charged molecule in a periodic cell is not the isolated one.** The
  periodic Coulomb term is an Ewald sum against a neutralizing background:
  acetate⁻ in a 14 Å box measured 1.45 eV below the same anion at `pbc=False`,
  while neutral molecules in the same box moved by under 3 meV.
- **`orb` is not part of `[all]`, and installs from wheels only on Python
  3.12.** orb-models pins `dm-tree==0.1.8`, whose newest wheels are cp312, so
  an `[all]` carrying it would stop installing on 3.13 and 3.14. The model
  itself runs on 3.13 — checked against the 3.12 energies, to the last digit —
  once that one pin is overridden; the README has the command, and CI now
  checks wheel availability rather than resolvability alone.
- **No Apple Silicon MPS.** Graph construction runs through NVIDIA Warp, which
  has no Metal backend, and the legacy edge methods either need float64 that
  MPS cannot hold or refuse a non-CPU device. `device="mps"` raises;
  `device="auto"` falls back to CPU.
- **Cross-checked against UMA.** On eight isolated molecules and ions — neutral,
  anionic and open-shell — `get_calculator("orb")` and
  `get_calculator("uma", task="omol")` with `uma-s-1p2p1` agreed to 0.18–5.87
  meV in total energy, on absolute energies of 1.5–6.3 keV. Force directions
  were identical and components agreed to 0.05 eV/Å, except the O₂ triplet at
  0.21 eV/Å.
- Fix axis-specific ASE PBC for `tensornet` and `matgl-chgnet`, with or without
  D3. MatGL 4.0.3 previously treated partial PBC as fully nonperiodic on its
  usual graph path. Partial-PBC results must be recomputed; full-PBC graph
  construction and pretrained weights are unchanged.
- Permit energy/force calculations with missing nonperiodic cell vectors,
  including D3. Report stress only when a physical 3D cell volume is defined
  and both calculators provide stress. For nonperiodic MatGL without D3,
  stress now uses the supplied cell volume instead of a unit volume.

## 0.5.6

Adds a provisional MatGL CHGNet backend while upstream retrained weights are pending.

- **`get_calculator("matgl-chgnet", model="matpes-pbe")`** and
  `model="matpes-r2scan"` load the existing CHGNet-PES-MatPES-2025.2.10 models.
  Default HF revisions are frozen to the weights used in validation.
- **Restore three-body force and stress derivatives.** Remove only the audited
  `no_grad()` block from this model instance's forward method. Require MatGL
  4.0.3 and reject unfamiliar source before downloading; other instances and
  the existing Ceder `chgnet` backend are unaffected.
- **These weights are not retrained.** Consistent energy derivatives do not
  imply universally improved benchmark accuracy. After upstream retrained
  models are released and validated, a future kit release will replace the
  temporary implementation and document the changed weights and behavior.
- Support PBE/r2SCAN D3(BJ), ASE stress conventions, and CPU/CUDA/MPS. D3 keeps
  the shared 14 Å/poly defaults and runs on CPU when the model uses MPS.
  See [validation](docs/matgl-validation.md) for measured scope.

## 0.5.5

Adds MatGL's PyG TensorNet MatPES potentials to the calculator factory.

- **`get_calculator("tensornet")` loads `TensorNet-PES-MatPES-PBE-2025.2`.**
  Select `model="matpes-r2scan"` for `TensorNet-PES-MatPES-r2SCAN-2025.2`.
  Full dated names and dated suffixes are also accepted; `revision=` can pin
  the official Hugging Face weights to a commit.
- **Install the new `matgl` extra**, also included in `all`. The lightweight
  core remains ASE/PyYAML only. The tested MatGL version is 4.0.3.
- **D3 follows the selected functional**: PBE or r2SCAN, using the existing BJ
  damping, 14 Å cutoff and polynomial smoothing defaults.
- **CPU, CUDA and Apple Silicon MPS are verified.** MPS converts the potential
  to float32 before device transfer; the D3 term runs on CPU. Stress uses
  ASE's eV/Å³ and six-component Voigt format rather than MatGL's GPa default.
- **MatGL CHGNet and M3GNet remain deferred** after upstream consistency issues
  were found during validation. Existing CHGNet behavior is unchanged.
  See [the validation record](docs/matgl-validation.md) for measured scope.

## 0.5.4

Moves the UMA default to the newest checkpoint, and adds MACE's electrostatics
foundation models.

- **`get_calculator("uma")` now loads `uma-s-1p2p1` instead of `uma-s-1p2`.**
  **This changes energies** — on a bulk Cu cell the two checkpoints differ by
  about 1.4 meV/atom (`-3.747989` against `-3.749434` eV, measured on both CPU
  and a V100) — so recompute anything you mean to compare against results from
  0.5.3 or earlier. The previous checkpoints stay selectable by name:
  `model="uma-s-1p2"`, `"uma-s-1p1"`, `"uma-m-1p1"`.

- **The `uma` extra now requires `fairchem-core>=2.22`** (was `>=2.20`).
  `uma-s-1p2p1` entered fairchem-core's model registry in 2.22.0; an older
  install answers the name with `KeyError`, listing the checkpoints it does
  have. Raising the floor is what makes the new default work out of the box.

- **Every extra now installs on Python 3.14.** `uma` — and therefore `all` —
  used to fail there, because fairchem-core declared `requires-python <3.14` and
  pinned `torch~=2.8.0`, which has no cp314 wheels. 2.22.0 lifted the cap and
  moved to `torch~=2.13.0`. The README's "Python versions" table and the CI
  `extras-resolve` expectations move with it; the mechanism that catches this in
  both directions stays.

  Note for GPU users on older cards: torch 2.13.0's default PyPI wheel is a
  CUDA 13 build, whose kernels start at `sm_75`. On a V100 (`sm_70`) it raises
  `cudaErrorNoKernelImageForDevice` at the first evaluation. That is a torch
  packaging matter rather than anything this project pins — install the CUDA 12.6
  build (`pip install torch==2.13.0+cu126 --index-url
  https://download.pytorch.org/whl/cu126`), which ships `sm_50` through `sm_90`.

- **MACE-Polar is selectable: `model="polar-1-s"` / `"polar-1-m"` /
  `"polar-1-l"`.** These are MACE's electrostatics foundation models, trained on
  OMol25, and they are the one group of checkpoints that upstream loads through
  `mace_polar` rather than `mace_mp`. Neither function accepts the other's
  names, so the model name switches the loader and nothing changes at the call
  site. Beyond energy, forces and stress, `calc.results` carries `dipole`,
  `charges`, `spins` and an electrostatic energy breakdown; MACE leaves those
  out of `implemented_properties`, so read them from `calc.results` —
  `atoms.get_dipole_moment()` raises `PropertyNotImplementedError` even when
  `calc.results["dipole"]` holds a value. They also read
  `atoms.info["external_field"]` (V/Å) alongside `atoms.info["charge"]` and
  `atoms.info["spin"]`, and, exactly like fairchem's `omol` task, substitute a
  neutral closed-shell system with no field when those keys are missing —
  without warning.

- **`dispersion=True` is refused for the three polar checkpoints.** OMol25 is
  computed at ωB97M-V, whose nonlocal VV10 term already carries the dispersion,
  so a D3 correction would double-count it. Same row as the MH-1 `omol` head.

- **A polar checkpoint you cannot load now says so before the download.** The
  published polar models unpickle classes from `graph_longrange`, which
  `mace-torch` does not depend on and which is not on PyPI — it is built from
  WillBaldwin0's `graph_electrostatics` repository. PyPI rejects direct
  references in uploaded metadata, so no extra here can install it; instead
  `get_calculator` raises `MissingDependencyError` naming the command:

  ```bash
  pip install git+https://github.com/WillBaldwin0/graph_electrostatics.git@v0.4.0
  ```

  Without that check the failure is `ModuleNotFoundError: No module named
  'graph_longrange'` from inside `torch.load`, after the download, naming
  neither MACE nor this package (ACEsuit/mace#1408). Note the name mismatch: the
  repository is `graph_electrostatics`, the distribution it builds is
  `graph_longrange`, and pip refuses the `graph_electrostatics @ git+…` spelling
  as an inconsistent name — so the bare URL above is the form that works.

## 0.5.3

Aligns the D3 correction's numerical settings with PFP's, so that the dispersion
term added to an NNP energy here is the same quantity PFP adds to its own.

- **`dispersion=True` now runs torch-dftd at `cutoff=14.0` Å with
  `cutoff_smoothing="poly"`,** rather than torch-dftd's defaults of 95 Bohr
  (50.3 Å) and no smoothing. **This changes energies** — recompute anything you
  intend to compare against results from 0.5.2 or earlier.

  The point is comparability. This package exists to put models side by side,
  and PFP is one of the models being compared; with torch-dftd's defaults in
  place, "SevenNet + D3" and "PFP + D3" carried *different dispersion terms*, so
  the difference between them was not only the difference between the models.

  The settings are PFP v7.0.0+'s, and Matlantis published the validation behind
  them: over the Wellendorff adsorption benchmark the shorter cutoff moves
  adsorption energies by an MAE of 0.0024 eV — negligible against the 0.01 eV
  scale those numbers are discussed at — and leaves the 90th percentile of the
  COD unit-cell-volume error unchanged, while raising the reachable system size
  from about 5000 atoms to roughly three times that. `cutoff_smoothing="none"`
  was a bug on PFP's side, fixed in v7.0.0; it leaves the force discontinuous at
  the cutoff radius, which is where a relaxation or an MD run meets it.

- **`dispersion_cutoff=` and `dispersion_cutoff_smoothing=` are new keywords**
  on every MLIP backend, so the previous behaviour — and any dataset built on
  it — stays reproducible with
  `dispersion_cutoff=50.3, dispersion_cutoff_smoothing="none"`. Like
  `dispersion_damping`, both are validated in `precheck_dispersion_xc()` before
  the checkpoint is downloaded.

- `cnthr`, the coordination-number cutoff, is deliberately left at torch-dftd's
  own default of 40 Bohr. torch-dftd clamps it to `cutoff` when it is larger and
  warns that it did, so at 14 Å the effective value is 14 Å — the same clamp
  PFP's stack goes through. Pinning it here would silently change what a caller
  who *raises* `cutoff` gets.

## 0.5.2

Makes the OMat24-trained variant of each backend selectable in one argument, and
stops a variant selector the model ignores from choosing its D3 parameters.

- **`get_calculator("mace", model="medium-omat-0")` (MACE-OMAT-0) now works.**
  It is a single-head checkpoint, and `head=` defaulted to `"omat_pbe"`, so the
  head guard added in 0.5.0 rejected it outright: the model was reachable only
  by knowing to pass `head=None`. `head` now defaults to `"auto"`, which resolves
  to `omat_pbe` for `mh-1` and to no head at all for the single-head checkpoints
  (`medium-omat-0`, `small-omat-0`, `medium-mpa-0`, `mace-matpes-pbe-0`,
  `mace-matpes-r2scan-0`, `small`/`medium`/`large`, …). An unlisted model or a
  local path also sends no head, so MACE's own error — which lists the heads the
  file actually has — is what a mismatch produces.

- **`get_calculator("sevennet", model="7net-omat")` (SevenNet-omat) now works,**
  likewise without a second argument: `modal` defaults to `"auto"`, sending
  `mpa` to the multi-fidelity models (`7net-omni`, `-i8`, `-i12`,
  `7net-mf-ompa`) and nothing to a single-fidelity one.

- **Fixed: a modal the model ignores no longer picks the D3 functional.** sevenn
  accepts `modal=` on a single-fidelity checkpoint, warns
  (`modal=... is ignored as model has no modal_map`), and drops it — but this
  package went on using it as the dispersion policy key. `model="7net-0",
  modal="matpes_r2scan"` therefore computed a PBE model and added **r2SCAN** D3
  parameters to it. The key is now the *resolved* modal, and an explicit modal a
  single-fidelity model cannot use raises instead of being silently dropped.
  MACE had the mirror image of the same defect (a head name the checkpoint does
  not carry); both now resolve through `"auto"`.

- **Dispersion policy rows for the single-variant checkpoints.** With no head or
  modal to key on, the model name does it: MACE `medium-omat-0` / `small-omat-0`
  and SevenNet `7net-omat` are OMat24 PBE(+U) → D3 `xc=pbe`; MACE
  `medium-mpa-0` → `pbe`, `mace-matpes-pbe-0` → `pbe`,
  `mace-matpes-r2scan-0` → `r2scan`. Models without a row keep falling back to
  the previous behaviour (SevenNet's single-fidelity `default` row) or to the
  unverified tier (MACE), so nothing that worked before changes verdict.

  Verified on real weights, `bulk("Cu", "fcc", a=3.6)`: MACE `medium-omat-0`
  −3.73953300 eV, SevenNet `7net-omat` −3.74727941 eV, against MACE
  `mh-1`/`omat_pbe` −3.74034995 eV — three architectures at the same reference
  level, within 8 meV, which is the cross-check that the right head/modal is
  active. `dispersion=True` adds −0.590604 eV in each case, the same D3(BJ)/PBE
  term.

- **Compatibility.** `head="omat_pbe"` and `modal="mpa"` written out explicitly
  keep working, and the defaults resolve to exactly what they were for
  `mh-1` and `7net-omni`. The one behaviour change is the error above, which
  replaces a silently wrong dispersion correction.

- **Documented: eSEN-30M-OMat cannot join the `uma` backend.** It was
  investigated for this release. `esen_30m_omat.pt` is a fairchem-core **1.x**
  checkpoint (`OCPCalculator`) in the gated repo `facebook/OMAT24`; fairchem-core
  2.x ships no eSEN architecture, and 1.10 pins `torch~=2.4`, `numpy<2` and
  Python `<3.13`, so it would need a third isolated environment the way MACE
  does. The finding is written down in the README and `AGENTS.md` rather than
  left to be rediscovered. The same OMat24/PBE(+U) reference level is available
  through MACE `medium-omat-0` and SevenNet `7net-omat`.

## 0.5.1

Gives the MACE backend a GPU accelerator setting, defaulting to `"auto"`.

- **`get_calculator("mace", accelerator=...)`** selects cuequivariance /
  openequivariance acceleration on CUDA: `"auto"` (default), `"cueq"`, `"oeq"`,
  `"none"`. Until now the flags were only reachable by passing `enable_cueq=`
  through `**kwargs`, undocumented, and with nothing to say when they went
  wrong. `enable_cueq=` / `enable_oeq=` still work and are treated as a
  deliberate choice.

- **`"auto"` measures rather than asking whether the package imports**, because
  the cheap question has been observed giving the wrong answer twice:

  - On a Tesla V100 (sm_70) with cuequivariance 0.11.1, the import succeeds,
    the calculator builds, and the *first energy evaluation* dies with
    `cudaErrorNoKernelImageForDevice` — the wheels ship kernels for newer
    architectures only. An import check would hand back a calculator that
    explodes later, mid-run.
  - [ACEsuit/mace#1298](https://github.com/ACEsuit/mace/issues/1298) reports
    cuequivariance returning +5500 eV where the plain model returns -200 eV on
    a multi-head checkpoint, raising nothing at all.

  So `"auto"` builds both models, compares them on a two-atom cell built from
  an element the checkpoint actually knows, and keeps the accelerated one only
  when the energies agree to 1e-3 eV — generous next to float32 noise (~1e-6
  eV), tight next to a 5700 eV error. Anything else falls back to the plain
  model with a `RuntimeWarning` naming the cause. The cost is one extra model
  build and two two-atom single points, and only when cuequivariance is
  installed at all; otherwise `"auto"` does nothing.

  Verified on a V100: `accelerator="auto"` warns, falls back, and returns
  -3.74034995 eV for `bulk("Cu")` — matching CPU float64 to 1e-13 eV — while
  `accelerator="cueq"` raises. The failed attempt does not poison the CUDA
  context: the fallback calculator keeps returning correct energies, checked on
  an 8-atom rattled supercell.

- **Behaviour change on GPUs where cuequivariance works.** 0.5.0 never enabled
  it; 0.5.1 does, when the probe agrees. Pass `accelerator="none"` to keep the
  old behaviour exactly.

## 0.5.0

Adds MACE — in a virtual environment of its own — and makes the larger SevenNet
Omni capacities selectable.

- **`get_calculator("mace", ...)` builds a MACE foundation model.** The default
  is MACE-MH-1 with its `omat_pbe` head at `default_dtype="float64"`, i.e.
  `get_calculator("mace")` == `get_calculator("mace", model="mh-1",
  head="omat_pbe", default_dtype="float64")`. float64 is what the MH-1 model
  card recommends and what geometry optimisation and phonons need; pass
  `"float32"` for faster MD. Verified against the real checkpoint: a CPU single
  point runs on all six heads, and `dispersion=True` on `omat_pbe` moves
  bulk Cu from -3.740350 eV to -4.330954 eV.

- **MACE must be installed in a separate virtual environment, and this release
  says so everywhere it can.** `mace-torch` pins `e3nn==0.4.4` while `sevenn`,
  `fairchem-core` and `mattersim` require `e3nn>=0.5.0` and `nequip`
  `e3nn>=0.6.0`, so no resolution installs MACE next to them:

  ```bash
  python -m venv .venv-mace
  .venv-mace/bin/pip install "ase-calculator-kit[mace]"
  ```

  The `mace` extra is therefore **not** part of `all`, which
  `tests/test_packaging.py` now enforces — `pip install "...[all,mace]"` can
  only fail. Requesting MACE from an environment that lacks it raises the usual
  `MissingDependencyError`, extended to explain the e3nn conflict and the second
  environment instead of suggesting an install that cannot succeed. This
  reverses the previous decision to exclude MACE from the package (AGENTS.md
  invariant 7), which is now "MACE ships, but never in the same environment".

- **An unknown MACE `head` is refused instead of silently answered.** MACE does
  not raise on a head the checkpoint does not have: it logs
  `Head <x> not found ... defaulting to the last head` and returns energies from
  that head, so a typo yields a plausible number at a different level of theory
  — the same failure shape as fairchem's silent `charge=0`/`spin=1`. The head is
  validated before the download, and again against the loaded checkpoint's
  `available_heads`.

  The head names come from the shipped `mace-mh-1.model`, not from the model
  card: the card advertises `rgd1_b3lyp`, the checkpoint carries
  `mp_pbe_refit_add`. The six real heads are `omat_pbe`, `mp_pbe_refit_add`,
  `oc20_usemppbe`, `matpes_r2scan`, `omol` and `spice_wB97M`.

- **Dispersion policy for every MACE head.** The head *is* the level of theory,
  so each one gets its own row: D3 `xc=pbe` for `omat_pbe`,
  `mp_pbe_refit_add` and `oc20_usemppbe`, `xc=r2scan` for `matpes_r2scan`, and a
  refusal for `omol` (ωB97M-VV10 already carries nonlocal dispersion) and
  `spice_wB97M` (ωB97M-D3(BJ) already includes D3). This follows the MH-1
  authors, who evaluate their PBE-trained heads with torch-dftd D3(BJ) and the
  PBE parametrisation and add nothing to the OMol head.

  One row deliberately follows the model paper rather than the dataset:
  `oc20_usemppbe` is described in the MH-1 paper as OC20 "computed at the PBE
  level" and is referenced to MP's PBE data, while OC20 as published is RPBE —
  which is what the SevenNet and UMA `oc20` rows use. Pass
  `dispersion_xc="rpbe"` to follow the dataset convention instead.

- **MACE on Apple Silicon: measured, and not supported.** Loading
  `mace-mh-1.model` with `map_location="mps"` fails with `Cannot convert a MPS
  Tensor to float64` — with `default_dtype="float32"` too, because the failure
  is in the checkpoint's stored tensors, not the compute dtype. Same cause as
  NequIP OAM. `device="mps"` raises, `device="auto"` resolves to CPU.

- **`7net-omni-i8` and `7net-omni-i12` are selectable.**
  `get_calculator("sevennet", model="7net-omni-i12", modal="mpa")`. They are the
  Omni recipe at larger capacity, so the whole `modal` table applies unchanged
  and the dispersion policy is shared. They are separate models, though, not
  refinements of a `7net-omni` number: do not mix them inside one campaign.

## 0.4.0

Adds control over the D3 damping function, corrects the OC25 dispersion entry,
and moves to sevenn 0.13.

- **`dispersion_damping=` selects Becke-Johnson or zero damping.**
  `get_calculator(..., dispersion=True, dispersion_damping="zero")` now reaches
  torch-dftd; the default stays `"bj"`, so existing calls are unchanged. Only
  `"bj"` and `"zero"` are accepted — torch-dftd's `zerom`/`bjm`/`dftd2` have no
  fitted parameters for the functionals in the policy table, and a typo that
  silently picked one would be worse than an error. The choice is validated in
  the precheck, before a multi-gigabyte checkpoint is loaded.

  This is not a cosmetic knob. D3 does not screen a metal's C6 coefficients, so
  on molecule-metal systems the two dampings can differ by a factor of two: for
  RPBE, benzene on Pt(111) picks up -4.6 eV of dispersion with BJ against
  -2.4 eV with zero damping.

- **Corrected: UMA `oc25` is RPBE + D3 with *zero* damping, not D3(BJ).**
  The dispersion policy table and `docs/models.md` both said BJ. The verdict was
  right — `dispersion=True` on `oc25` double-counts and is still refused — but
  the stated reference level was wrong, and it is the line a reader copies into
  a methods section. Confirmed against the OC25 dataset metadata (VASP 6.3.2,
  RPBE, D3 zero damping, 400 eV cutoff, non-spin-polarized).

- **`sevenn>=0.13`** (was `>=0.12,<0.13`). Verified on GPU that 0.13.0 loads
  `7net-omni` and reproduces 0.12.1 bit-for-bit across all six modals
  (`mpa`, `omat24`, `oc20`, `oc22`, `matpes_pbe`, `matpes_r2scan`).

- **Removed the sevenn debug-print filter.** 0.13 no longer prints the
  `cueq`/`flash` pairs from `SevenNetCalculator.__init__`, so
  `_without_sevennet_debug_prints()` had become a no-op.

## 0.3.5

Reworks how a release is cut, following pymatgen's arrangement. No runtime
behavior changes.

- **Publishing a GitHub Release is now the whole release.** It uploads to PyPI
  *and* is the event the Zenodo webhook listens for, so the artifact and its
  DOI can no longer come from different commits. Previously a tag push built
  without uploading and a second manual dispatch did the upload — which is how
  0.3.3 reached PyPI but never got a DOI. A manual run of the workflow is now
  always a TestPyPI dry run; there is no path to PyPI except a published
  release.
- **The test suite gates the upload.** `release.yml` calls `ci.yml` and builds
  nothing until it passes. Until now the two workflows were independent, so a
  red suite could not stop a permanent PyPI upload.
- **The version is derived from the git tag** via `setuptools-scm` instead of
  being written into `pyproject.toml`. It had to be kept in step across three
  files, and in 0.3.3 it was not: that release shipped a `CITATION.cff` still
  announcing 0.3.2. `CITATION.cff` remains hand-written — Zenodo reads it — but
  a test now holds it to the newest `CHANGELOG.md` entry.
- Re-running a partly-failed upload is a no-op rather than an error
  (`skip-existing`).

## 0.3.4

A metadata-only release. No runtime behavior changes.

- Correct `CITATION.cff`, which shipped in 0.3.3 still carrying `version:
  0.3.2`, and add `date-released`. Zenodo reads this file when it mints the
  DOI, so a stale version there would misdescribe the archived record.

## 0.3.3

Turns two documented-but-unenforced invariants into tests, and makes the
package citable. No runtime behavior changes.

- **Citation metadata.** `CITATION.cff` and `.zenodo.json` describe the work for
  Zenodo and for GitHub's "Cite this repository", `docs/releasing.md` documents
  the PyPI and Zenodo publication paths, and the package authors are now named
  individually — 0.3.2 shipped with only the `ishikawa-group` organisation in
  its `Author` field, which PyPI cannot retroactively correct.
- **`dispersion.py` and `docs/models.md` are now checked for drift.** The two
  were required to stay in sync, but nothing verified it — and that table is
  where a reader learns *why* a model refuses `dispersion=True`.
  `tests/test_models_doc_sync.py` parses the table and compares it against the
  policy entries in both directions, including the D3 `xc` for every allowed
  row. The table's first column now names every policy key in backticks, which
  is what the parser reads (`default`, `1M`/`5M`, `S`/`M`/`L`/`XL`).
- **CI resolves every extra on every supported Python** in a new
  `extras-resolve` job, using `uv pip compile` — resolution only, nothing is
  downloaded or installed, so it takes seconds. Until now the fast suite mocked
  the NNP backends, so nothing noticed an upstream cap or conflict until a user
  hit it; the `uma`/Python 3.14 incompatibility shipped in 0.3.2 was found by
  hand. The job's expectations mirror the README support table, so it also
  fails when an extra we document as unavailable starts working and the docs
  need updating.
- `docs/code-guide_ja.md` gains a section on molecular charge and spin — which
  backend accepts them, that UMA silently falls back to a neutral singlet, and
  why `get_calculator` has no `charge=`/`spin=` keyword.

## 0.3.2

- **First release published to PyPI**: `pip install ase-calculator-kit`.
- **Support Python 3.14.** `requires-python` drops its `<3.14` upper bound: a
  cap is baked into every uploaded file and makes the package invisible to a
  newer interpreter even where it works, and it can only be lifted by a new
  release. The core plus the `chgnet`, `sevennet`, `mattersim`, `nequip`, and
  `dispersion` extras are verified on 3.14; CI now runs 3.12, 3.13, and 3.14.
- The `uma` extra (and therefore `all`) does **not** install on Python 3.14:
  `fairchem-core` declares `requires-python = ">=3.11,<3.14"` and pins
  `torch~=2.8.0`, which has no cp314 wheels. Left unmarked on purpose, so pip
  fails with an error naming `fairchem-core` rather than quietly installing
  nothing. No change here will be needed once fairchem-core supports 3.14.
- Fix a stale README claim that SevenNet ships as a base dependency; the default
  install has been ASE + PyYAML only since 0.3.0.

## 0.3.1

### Molecular systems

- **Fix a wrong `modal` description.** SevenNet's `omol25_low` was documented as
  "molecular / high-fidelity"; it is in fact the **low-spin** OMol25 task, the
  counterpart of the high-spin `omol25_high`. Both are ωB97M-V — the split is by
  spin state, not by accuracy.
- Document the remaining `7net-omni` tasks that were missing entirely:
  `mp_r2scan`, `oc20`, `oc22`, `odac23`, `spice`, `qcml`, and `pet_mad`.
- Document that **SevenNet takes no total charge or spin multiplicity** (sevenn
  has no such input), so its molecular modals cannot describe ions or a chosen
  open-shell state. UMA's `omol` task is the option that can.
- Document that **UMA does not fail when `charge`/`spin` are missing**: fairchem
  logs a warning, writes `charge=0` / `spin=1` into the `atoms.info` you passed
  in, and returns a neutral closed-shell result — so an ion or radical comes back
  silently wrong. New README section "Molecular systems (charge and spin)" with
  anion and radical examples.

### Dispersion policy corrections

Molecular reference data is nearly always dispersion-corrected, and four tasks
were sitting on the overridable "unverified" tier where a stray `dispersion_xc=`
could have double-counted it. They are now always refused:

- SevenNet `spice` — SPICE is ωB97M-**D3(BJ)**/def2-TZVPPD.
- SevenNet `qcml` — QCML applies the **MBD-NL** many-body dispersion correction.
- SevenNet `odac23` and UMA `odac` — ODAC23 is **PBE-D3**.
- UMA `omc` — OMC25 is **PBE+D3**.

Newly allowed, with a verified functional: SevenNet `mp_r2scan` (D3 `xc=r2scan`)
and `pet_mad` (D3 `xc=pbesol`). `omat24` and `oc22` are relabelled PBE(+U) to
match SevenNet's own table; their D3 `xc` is unchanged.

No model/task/modal is left on the "unverified" tier. The tier itself stays, for
tasks a future upstream release adds.

### Packaging and docs

- Suppress the `cueq/False/flash/False` debug lines that sevenn 0.12.1 prints
  unconditionally when constructing `SevenNetCalculator`; any other stdout from
  the model load is still forwarded.
- Prepare for PyPI: publish compatible version ranges instead of exact `==`
  pins (the tested combination moves to `constraints.txt`), declare the license
  as a PEP 639 SPDX expression, add `py.typed` so downstream type checkers see
  the annotations, add Changelog/Issues URLs and Python 3.12/3.13 classifiers,
  and add a release workflow that builds and version-checks a `v*` tag. Uploading
  stays a manual `workflow_dispatch` step until PyPI Trusted Publishing is set up.
- Document the public API surface in the README and add `AGENTS.md`.
- `examples/run_all_models.py` covers every documented SevenNet modal, plus an
  OH⁻ anion and an OH radical through UMA `omol`.

## 0.3.0

- Make the default installation lightweight: only ASE and PyYAML are required.
- Move each NNP stack into an explicit extra: `chgnet`, `sevennet`, `mattersim`,
  `nequip`, and `uma`.
- Add `all` for every supported NNP plus D3, and `dispersion` for D3 alone.
- Improve missing-dependency errors so they show the exact extra to install.

## 0.2.2

- Verify dispersion functionals for models that were previously refused, moving
  them from the "unverified" tier to "allowed" (auto `xc`):
  - NequIP OAM (S/M/L/XL): PBE(+U)-level -> D3 `xc=pbe`.
  - SevenNet `oc20` -> `xc=rpbe`, `oc22` -> `xc=pbe`, `matpes_r2scan` -> `xc=r2scan`.
  - CHGNet keyed by model name: `0.3.0`/`0.2.0` (MPtrj, PBE) -> `xc=pbe`,
    `r2scan` (r2SCAN transfer learning) -> `xc=r2scan`. Fixes `dispersion=True`
    being refused for an explicitly-named CHGNet model.
- Keep `docs/models.md` and `dispersion.py` in sync with the above.

## 0.2.1

- Probe every MLIP backend on Apple Silicon (MPS) with a real single point and
  reconcile the `device="mps"` support flags with the measured results.
- Enable SevenNet `device="mps"` (validated locally with `7net-omni`).
- Confirm CHGNet and MatterSim `device="mps"` (already enabled) still compute
  energy and forces on MPS.
- Keep NequIP MPS disabled — PyTorch MPS lacks float64, which the packaged OAM
  models require (`Cannot convert a MPS Tensor to float64`).
- Document that UMA / fairchem does not support MPS: `fairchem-core` asserts
  `device in {"cpu", "cuda"}`.
- Add an "Apple Silicon (MPS) support" matrix to the README and backend
  pass-through tests for SevenNet (mps) and UMA (mps rejected).

## 0.2.0

- Add the NequIP OAM backend with the S, M, L, and XL model variants from
  nequip.net.
- Enable MatterSim `device="mps"` after local Apple Silicon validation.
- Document NequIP and MatterSim MPS behavior.

## 0.1.0

- Initial ase-calculator-kit release with MLIP and config-only DFT calculator
  factories.
