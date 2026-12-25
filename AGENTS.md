# AGENTS.md

Working notes for AI coding agents (Claude Code, Codex/GPT, Copilot, and
others) on `ase-calculator-kit`. Human-facing documentation lives in
[`README.md`](README.md); this file holds the repository map, invariants, and
conventions that are easy to violate without reading the whole codebase.

Read this file before editing. If a change contradicts an invariant below,
say so explicitly instead of silently changing the behavior.

## What this package is

A thin factory layer. It does **not** implement any physics: it maps a name
plus keywords onto an upstream ASE calculator (`chgnet`, `matgl`, `sevenn`, `mattersim`,
`nequip`, `fairchem-core`, `ase.calculators.vasp`, `ase.calculators.espresso`, `ase.calculators.cp2k`)
and returns an ASE calculator. `orb-models` is in that list too. New behavior
belongs upstream unless it is about *selection*, *validation*, or
*reproducibility*.
The molecular PySCF/GPU4PySCF adapter is a user-authorized exception to
returning an existing upstream ASE calculator: it converts ASE structures and
units, and delegates all energies/analytic gradients to upstream. It supports
nonperiodic molecules only, reads explicit charge and spin/multiplicity from YAML and/or atoms.info, and
never silently falls back from GPU to CPU. Factory settings remain YAML-only; atoms.info carries structure-specific state.
Conflicting electronic states raise before cache reuse; info-only state changes
must invalidate the PySCF cache. atoms.info spin is multiplicity, YAML spin is 2S.
PySCF runs in-process, so no external profile.command is required. Its optional
extras stay outside `all`; CUDA 12 wheels target Linux x86_64 and Python 3.12/3.13.

Since 0.7.0 `get_batch_calculator` returns the backend's own torch-sim model
instead, wrapped in `KitBatchModel` (invariants 13-15). Its one piece of
arithmetic is the user-authorized batched D3 adapter, which runs torch-dftd's
existing module on a batch so that `dispersion=True` keeps one meaning.

The explicit temporary exception is `matgl_chgnet.py`: a user-authorized,
source-guarded, instance-local three-body gradient correction for MatGL 4.0.3.
Replace it after validating upstream retrained CHGNet weights.
The user-authorized `_matgl_pbc.py` input adapter also makes TensorNet and
MatGL CHGNet honor each axis of `atoms.pbc`, including when D3 is enabled.
It retains the upstream full-PBC graph path and never changes model weights.
The user-authorized `_fairchem_mole.py` (0.7.0) binds a `torch.split` version
of fairchem-core's `MOLE.forward` (identical in 2.24.0 and 2.27.0) to the MOLE layers of the kit's UMA
batch model only: the same per-system linear maps and weights, without the
per-slice backward that grew with the number of systems per checkpoint block.
It is guarded by version and source hash; anything else keeps upstream with a
warning. Report upstream before relaxing the guard.

## Repository map

```
src/ase_calculator_kit/
  __init__.py        public API surface; __all__ is the contract
  factory.py         get_calculator / get_mlip_calculator / get_dft_calculator,
                     get_batch_calculator, available_* helpers, DFT kwarg validation
  batch.py           batch_singlepoint / batch_relax / batch_md / to_batch_state
                     (torch-sim runners; imports torch only inside the calls)
  _torchsim.py       KitBatchModel (upstream torch-sim model + D3 + charge/spin
                     guard) and TorchDFTD3BatchModel; imports torch_sim at top,
                     so only ever imported lazily (backends/_batch.py)
  registry.py        name -> backend class maps (MLIP_BACKENDS, DFT_BACKENDS)
  device.py          resolve_device(): "auto"/"cuda"/"cpu"/"mps" + allow_mps gate
  dispersion.py      per-model D3 policy table, wrap_with_d3(), prechecks
  errors.py          CalculatorKitError, MissingDependencyError, DispersionError
  config.py          YAML load / deep_merge / resolve / write-resolved-config
  backends/base.py   BaseBackend: every backend implements create_calculator();
                     create_batch_model() defaults to BatchNotSupportedError
  backends/mlip/     chgnet.py matgl.py sevennet.py mattersim.py nequip.py fairchem.py
                     matgl_chgnet.py, _matgl_pbc.py (MatGL compatibility adapters)
                     _fairchem_mole.py (UMA batch MOLE split, version-guarded)
                     orb.py (OrbMol-v2; outside `all` — invariant 11)
                     mace.py (separate environment — invariant 7)
  backends/dft/      vasp.py espresso.py cp2k.py pyscf.py _pyscf_support.py
  py.typed           PEP 561 marker; keep it listed in [tool.setuptools.package-data]
tests/               fast unit tests + test_singlepoint_cpu.py (marked slow)
tests/gpu/           tsubame_*.py: validation and profiling scripts for a GPU
                     node (not collected by pytest; run by hand per release)
constraints.txt      exact tested versions behind the pyproject ranges
examples/            run_all_models.py, examples/dft/*.yaml
docs/models.md       per-model training functional and dispersion policy
docs/code-guide_ja.md 実装ガイド（日本語）
```

Adding a backend touches, in order: `backends/mlip/<name>.py`,
`backends/__init__.py`, `registry.py`, `dispersion.py` (policy entry),
`pyproject.toml` (extra + `all`), `constraints.txt` (exact tested version),
`errors.py` (extra mapping), tests, README, `docs/models.md`, and the
`extras-resolve` expectations in `.github/workflows/ci.yml`.
For external DFT backends use `backends/dft/<name>.py`, its `__init__.py`,
config envelope validation and DFT examples/docs. CP2K is already part of ASE:
it needs no extra, dispersion policy row, constraint or extras-resolve change.

## Invariants

These are deliberate design decisions, not oversights.

1. **DFT is config-only.** `get_calculator("vasp", encut=520)` must raise
   `TypeError`. Only `config=`, `overrides=`, `write_resolved_config=` are
   accepted (`factory.py:_DFT_ALLOWED_KWARGS`). Do not "helpfully" forward
   extra keywords — the point is that DFT conditions live in a reviewable YAML
   file, not in scattered Python call sites.
2. **DFT execution is explicit.** VASP configs require `profile.command`; QE
   requires `profile.command`, `profile.pseudo_dir`, and `pseudopotentials`.
   CP2K requires `profile.command`, `profile.data_dir` and explicit parameters
   `xc`, `basis_set`, `pseudo_potential`, `cutoff` (eV); null delegates to inp.
   Reject auto pseudopotentials; resolve data filenames to absolute paths.
   Never fall back to environment variables (`VASP_COMMAND`, `ASE_*`) — a run
   must be reproducible from the config alone.
3. **Missing NNP packages surface as `MissingDependencyError`,** naming the
   packaging extra. Import backend packages *inside* `create_calculator()`,
   never at module import time, so `import ase_calculator_kit` works without
   torch installed.
4. **Dispersion is policy-gated.** `dispersion=True` is refused with
   `DispersionError` for models whose training functional already includes
   dispersion, and requires an explicit `dispersion_xc` for unverified
   functionals. The table in `dispersion.py` and `docs/models.md` must stay in
   sync; changing one without the other is a bug, and
   `tests/test_models_doc_sync.py` now enforces it in both directions. Write
   every policy key in backticks in the table's first column — that is what the
   parser reads.
5. **`dispersion=True` changes the return type** to
   `SumCalculator([backend_calc, d3_calc])`. Anything that assumes the backend
   class comes back is wrong.
6. **MPS support is measured, not assumed.** `resolve_device(..., allow_mps=)`
   is `True` for CHGNet, TensorNet / provisional CHGNet (MatGL), SevenNet, and
   MatterSim, because those were validated with a real single point on Apple Silicon. Do not flip a flag
   without running the calculation; record the result in the README matrix.
7. **MACE ships, but never in the same environment.** `mace-torch` pins
   `e3nn==0.4.4`; `sevenn`, `fairchem-core` and `mattersim` require
   `e3nn>=0.5.0` and `nequip` `>=0.6.0`. Since 0.5.0 the backend exists and the
   answer to the conflict is a second virtual environment, not exclusion — so
   the `mace` extra must stay **out of `all`** (`tests/test_packaging.py`
   enforces it), `MissingDependencyError` must keep explaining *why* a second
   environment is needed, and CI resolves `mace` on its own. Do not "fix" the
   conflict by relaxing another backend's `e3nn` floor.
8. **Published requirements are ranges; exact pins live in `constraints.txt`.**
   `pyproject.toml` uses compatible ranges (`ase>=3.28,<4`) so the package can be
   installed alongside whatever ASE/NNP versions a user already has — an
   `==`-pinned library is uninstallable for half its audience. `constraints.txt`
   holds the exact tested combination and is what CI installs with `-c`. The
   `dev` extra is the one exception and stays `==`-pinned, so a ruff release
   cannot turn CI red on an unrelated PR. `tests/test_packaging.py` enforces
   both halves of this. Widen a range only after testing the new version.
9. **The default install stays lightweight** (since 0.3.0): the base
   dependencies are ASE and PyYAML only, so a bare
   `pip install ase-calculator-kit` does *not* pull in torch. Every NNP stack
   lives behind its own extra. Promoting a backend to a base dependency reverses
   a deliberate release decision — do not do it without agreement.
10. **`requires-python` carries no upper bound.** A cap is written into every
    file uploaded to PyPI and cannot be edited afterwards, so it makes the
    package invisible to a newer interpreter until a fresh release goes out —
    even when the code runs there fine. Backends that lag a Python release cap
    themselves — `fairchem-core` declared `<3.14` until 2.22.0 lifted it, and as
    of 0.5.4 no backend caps below 3.14 — and pip then names the backend in the
    error. Do not paper over that with an environment marker on the extra: a
    marker makes the install *succeed* while silently omitting the backend.
    `tests/test_packaging.py` enforces the absence of a cap, and the
    `extras-resolve` CI job (expectations mirroring the README table) is what
    catches the change in either direction.
11. **The `orb` extra is outside `all` for a Python-version reason, not a
    conflict.** Since 0.5.7 the backend exists and `orb-models` co-installs
    happily with every other backend — no e3nn problem, no second environment.
    What it cannot do is install on Python 3.13 or 3.14: it pins
    `dm-tree==0.1.8`, whose newest wheels are cp312, so an `all` containing it
    would stop installing on two of the three supported interpreters. That is
    why the extra exists and why `all` must keep not containing it
    (`tests/test_packaging.py` enforces it, and the `extras-resolve` job's
    second step pins the wheel reality with `--only-binary dm-tree`, because a
    plain resolve is happy to plan a source build). Do not paper over this with
    an environment marker — invariant 10 applies. When upstream relaxes the pin
    (orbital-materials/orb-models#168), the CI step fails, and *that* is when
    the installation guide and this invariant get revisited.
12. **The MACE backend selects upstream loaders by model name.** Since
    0.5.4, `POLAR_MODELS` (`polar-1-s/m/l`) load through `mace_polar`;
    since 0.5.10, `omol-0` loads through `mace_omol(model="extra_large")`. Other
    models use `mace_mp`. These functions do not accept each other's
    checkpoint names, so the name *is* the selector and there is no keyword to
    add. `mace_polar` is imported only on the polar path, so an install predating
    it reports a missing mace-torch rather than a missing MACE-MP.

13. **Batch mode wraps upstream torch-sim models; it adds no model physics.**
    Since 0.7.0 `get_batch_calculator` returns `KitBatchModel` around the
    backend's *own* torch-sim interface (`sevenn.torchsim`,
    `fairchem.core.calculate.torchsim_interface`, `mattersim.torchsim`,
    `nequip.integrations.torchsim`, `mace.calculators.mace_torchsim`,
    `orb_models...orb_torchsim`). A backend without one (CHGNet, MatGL) raises
    `BatchNotSupportedError` naming the reason; do not write a torch-sim model
    for it here. Each `create_batch_model()` must run the same selection checks
    as its `create_calculator()` (modal/task/head resolution, D3 policy, FlashTP)
    *before* importing torch-sim or loading weights.
14. **Batch `dispersion=True` is the ASE path's D3, not a new one.**
    `TorchDFTD3BatchModel` evaluates torch-dftd's `DFTD3Module` (same params,
    float32, bidirectional, 14 Å + poly by default) on the batch with a
    `torchsim_nl` neighbour list. torch-sim's `D3DispersionModel` and sevenn's
    `SevenNetD3Model` use a ~50 Å hard cutoff — a different quantity — so do not
    swap them in for speed. `tests/test_batch_torchsim.py` pins the parity.
15. **Batch helpers never drop information silently.** torch-sim's
    `atoms_to_state` drops ASE constraints and `atoms.info`, and `ts.optimize`
    converges on energy by default. `to_batch_state` carries `FixAtoms`, refuses
    every other ASE constraint, and validates charge/multiplicity for molecular
    models; `KitBatchModel.forward` refuses a molecular state without them
    (fairchem/MACE fill 0 silently); `batch_relax` converges on force.
    Returned `Atoms` are copies of the inputs with results attached, NaN
    included (`_finish` once dropped NaN forces, which surfaced as
    `PropertyNotImplementedError`); every structure is checked before the
    first pbc group runs. A model may refuse structures with no periodic axis
    (`nonperiodic_error`, MatterSim).
    With `autobatcher` true (`"auto"` on CUDA) the helpers choose the batch
    size themselves: **the largest that fits** (user decision for 0.7.1), at
    most `max_memory_fraction=0.7` of the GPU memory free at the start of each
    call (user decision for 0.7.0). Sizes double until the next would pass the
    cap, OOM (both messages: orb's torch-sim 0.6.0 knows only PyTorch's), or
    the input runs out. Do not bring timing back into this choice: 0.7.0
    stopped when a doubling was not 3 % faster, and a call of 40-90 ms can
    lose as much again to a busy node, so relaxations could run at 16, 4 or
    1 structure where 128 fitted
    (`docs/validation-records.md`, 0.7.1). The largest batch was the fastest for
    SevenNet, MACE and MatterSim; UMA lost 3 % on slabs and 13 % on 2048
    ethanol molecules, accepted for a choice that cannot go badly wrong.
    `batch_singlepoint` measures the size on the input itself
    (`_singlepoint_group`): structures, largest first, run in batches of 1, 1,
    2, 4, ..., every result is kept, and the rest is packed at the largest size
    that fitted, so the search computes nothing twice. Each size is checked
    against the cap before it runs, scaled from the largest batch so far.
    `batch_relax`/`batch_md` need the size first and run copies of the largest
    structure once per size (`_plan_batch`). Both leave the first call of one
    structure out of the memory reading: UMA held 1.5 GB in it and 0.1 GB in
    the next, which on a nearly full GPU would end the search at one. Do not go back to torch-sim's
    probe, which grows to OOM or 500 000 atoms (1083 s for five UMA structures
    on an H100 MIG slice) and runs two or three times per `ts.optimize` call.
    Plans are cached on the model per pbc and fraction (`_reuse_plan`), shared
    by all helpers, and reused within 25 % of the measured structure's metric
    (a slab's metric follows its bounding box, so relaxed outputs never match
    exactly) when the search was complete or the input is within 25 % of the
    largest batch it ran; a later larger input carries on from there. An input
    up to twice the largest batch run is one batch, if that batch's memory
    scaled to it fits the cap; without that, 5 structures would run as 4 + 1
    on every call. Every reuse reads the free memory first (`_free_memory`
    counts PyTorch's cached blocks and never empties the cache, which would
    make each call allocate again) and takes the largest measured size that
    fits now (`_largest`); the stored plan is not changed, so the size returns
    when the memory does. The
    metric is torch-sim's formula, computed once on the CPU
    (`_memory_metrics`; models differ: fairchem declares `n_atoms`, most
    others `n_atoms_x_density`). Single points call the model directly:
    `ts.static` with a `BinningAutoBatcher` recomputed the metric on the GPU
    per call, 1.7 ms per slab, as much as SevenNet's forward pass. Relax and
    MD hand the limit to torch-sim's `InFlightAutoBatcher` (converged
    structures leave, waiting ones join) and `BinningAutoBatcher`, which
    recompute the metric in float32, hence the 1e-4 margin on the limit.
16. **SevenNet `enable_flash` defaults to `"auto"`** (user decision for 0.7.0):
    FlashTP when CUDA + `flashTP_e3nn` + no cueq/oeq, else e3nn, with one
    warning on CUDA without FlashTP. `True` keeps the strict 0.6.2 checks. A
    FlashTP fallback under `"auto"` warns; under `True` it raises. FlashTP can
    never be an extra (PyPI forbids direct references; it needs a local nvcc
    build), so do not try to add one.

## Conventions

- Python `>=3.12`, with no upper bound — see invariant 10. `from __future__
  import annotations` at the top of every module; modern typing
  (`str | None`, `dict[str, Any]`).
- All `create_calculator()` parameters are keyword-only (`*,`) with defaults,
  ending in `**kwargs` forwarded to the upstream calculator.
- Docstrings are NumPy-style and carry the *chemistry* rationale (when to pick a
  model/modal/task), not just the mechanics. Keep that habit — it is the main
  reason the docstrings exist.
- Comments explain *why*, sparingly. Match the surrounding density.
- Line length and lint: `ruff check src tests examples` must pass.
- Backend names are lowercased before lookup; keep new names lowercase.

## Verification

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]" -c constraints.txt   # add ,all for slow tests
.venv/bin/pytest                        # fast suite; slow tests deselected
.venv/bin/ruff check src tests examples
.venv/bin/pytest -m slow                # real single points, downloads weights
.venv/bin/pytest -m slow -s             # with the tqdm progress bar

# orb (invariant 11) needs Python 3.12; it shares the main environment
# otherwise. On 3.13+ add an override for orb-models' dm-tree pin.
uv venv --python 3.12 .venv-orb
uv pip install --python .venv-orb/bin/python -e ".[orb,dev]" -c constraints.txt
.venv-orb/bin/pytest -m slow -k orb

# MACE (invariant 7) is verified from its own environment. The fast suite is
# identical there; in the slow suite the MACE cases run and every other case
# skips as "backend not installed", which is exactly the intended split.
python -m venv .venv-mace
.venv-mace/bin/pip install -e ".[mace,dispersion,dev]" -c constraints.txt
.venv-mace/bin/pytest -m slow -k mace

# Batch mode: test_batch_torchsim.py runs only where torch-sim is installed
# (CI has none, so there it skips). It needs no weights.
uv venv .venv-batch && uv pip install --python .venv-batch/bin/python \
    -e ".[sevennet,dispersion,batch,dev]" -c constraints.txt
.venv-batch/bin/pytest tests/test_batch_torchsim.py tests/test_batch_factory.py
# orb + batch needs torch-sim 0.6.0 (orb-models pins nvalchemi-toolkit-ops<0.4),
# so drop constraints.txt's torch-sim line for that environment:
grep -v '^torch-sim-atomistic==' constraints.txt > /tmp/c-orb.txt
uv pip install --python .venv-orb/bin/python -e ".[orb,batch,dev]" -c /tmp/c-orb.txt
# GPU parity and timings: tests/gpu/tsubame_validation_070_batch.py
```

- `addopts = "-m 'not slow'"` in `pyproject.toml` deselects the slow suite by
  default. Do not run `-m slow` casually: it downloads model weights (GBs) and
  needs `.[dev,all]`.
- CI (`.github/workflows/ci.yml`) runs the fast suite plus `ruff check` on
  Python 3.12, 3.13, and 3.14. Assume no GPU and no Apple Silicon in CI.
- A second job, `extras-resolve`, resolves every extra against every supported
  Python with `uv pip compile` (resolution only — nothing is downloaded or
  installed). Its expectation list mirrors the "Python versions" table in the
  README, so it fails both when an extra stops resolving and when one we
  document as unavailable starts working. In the latter case, update the README
  table and the expectation list together.
- Backend tests inject fake modules into `sys.modules`
  (see `tests/test_sevennet_backend.py`) rather than importing real NNP
  packages. Follow that pattern for new backends — fast tests must not download
  anything.
- Do not commit or push unless asked.

## Releasing

Never cut a release unless explicitly asked. `docs/releasing.md` has the full
path, including the one-time PyPI and Zenodo setup; this is what an agent needs
in order not to break it.

**Publishing the GitHub Release is the entire release.** That one event runs
`ci.yml`, builds from the tag, uploads to PyPI via Trusted Publishing (OIDC, no
stored token), and — through Zenodo's webhook — mints the DOI. A pushed tag on
its own ships nothing.

```bash
# 1. Land the notes first: a `## X.Y.Z` section in CHANGELOG.md, and the
#    matching version + date-released in CITATION.cff.
git tag -a vX.Y.Z -m "ase-calculator-kit X.Y.Z"
git push origin vX.Y.Z
gh release create vX.Y.Z --title "ase-calculator-kit vX.Y.Z" --notes "..."

# Rehearsal: a manual run always targets TestPyPI, whatever the ref.
gh workflow run release.yml --ref main
```

Three things make this go wrong, and all three have happened here:

1. **Do not write a version number anywhere but `CITATION.cff`.**
   `setuptools-scm` derives it from the tag. When the number lived in several
   files, they drifted — 0.3.3 shipped a `CITATION.cff` still announcing 0.3.2.
   `CITATION.cff` stays hand-written only because Zenodo reads it, and
   `test_citation_version_matches_the_newest_changelog_entry` pins it to the
   newest `CHANGELOG.md` heading.
2. **Do not upload to PyPI by any other route.** Filenames there are immutable:
   a version can be yanked but never re-uploaded, so a mistake costs a version
   number. Rehearse on TestPyPI.
3. **Zenodo only archives releases published after its webhook was installed**,
   and never retroactively. 0.3.3 has no DOI for exactly that reason. The
   concept DOI `10.5281/zenodo.21807793` always resolves to the newest version
   and never changes, so it needs no per-release edit.

## Known upstream quirks

- **Loading a NequIP model sets torch's default dtype to float64 for the
  whole process.** nequip 0.18's compiled-model loader calls
  `set_global_state()`, which runs `torch.set_default_dtype(torch.float64)`
  once and never restores it; ASE and batch paths alike (measured 2026-12-04
  on an H100). SevenNet's ASE calculator (e3nn `Linear`) and UMA's Nitro
  `prepare_for_inference` built afterwards raise dtype errors; SevenNet's
  batch model gave unchanged numbers. Failures are loud, so the kit documents
  it (`docs/backends.md`, `docs/batch.md`) and does not restore the dtype:
  that would change nequip's own environment and needs the user's decision
  plus a GPU re-validation. `tests/gpu/tsubame_validation_070_batch.py` refuses
  to run `nequip` together with anything else.

- **torch-sim 0.7 made `state.pbc` per system, and upstream wrappers disagree
  on it.** Read and run on an H100, 2026-12-25. nequip up to 0.19.2 does
  `pbc.unsqueeze(0).expand(n_systems, 3)`, which raises on the new shape;
  `KitBatchModel(shared_pbc=True)` shows it one triple (`_SharedPbcState`).
  When nequip learns the new shape, make its flag depend on the version.
  fairchem-core 2.24-2.26 need 0.6: they also hand that one triple to
  torch-sim's own `pbc_wrap_batched`, which 0.7 refuses, so no adapter of the
  state helps. fairchem-core 2.27 needs 0.7 and fails on 0.6 with a bare
  `AssertionError`; only its `torchsim` extra declares that. The kit refuses the
  wrong pair (`_check_torch_sim_pair`). sevenn 0.13, mattersim 1.2.5 and
  mace-torch read both shapes.

- **mattersim's torch-sim wrapper computes NaN for some molecules.** Measured
  2026-12-04 (mattersim 1.2.5, H100): for a rattled `molecule("H2O")` with
  `pbc=False`, `TorchSimWrapper` (which builds its own placeholder box and
  wraps positions into it) produced 7 graph edges instead of 6 and a NaN
  energy; the ASE path gave -14.0715 eV, and the same molecule shifted by
  +5 Å matched it in batch. The unrattled molecule happened to match. The
  batch model therefore refuses structures with no periodic axis
  (`NONPERIODIC_BATCH_ERROR` in `backends/mlip/mattersim.py`); a kit-side
  shift would be a new input adapter and needs user authorization. Report
  upstream before relaxing.

- **mattersim batch relaxations can end with NaN positions.** Measured
  2026-12-25 (mattersim 1.2.5, torch-sim 0.6.2, H100) on 150 rattled Pt(111) +
  CO slabs: 17-29 ended with every movable atom at NaN under L-BFGS and 42-46
  under FIRE, with and without D3, at batch 16 and 150, for `pbc` with and
  without the slab normal, in 0.7.0 as well. The bare slab never did, and ASE's
  L-BFGS relaxed 12 of 12 failing structures. Cause unknown. The forces then
  read zero, which passes the force test, so `batch_relax` also asks for finite
  positions before it reports `info["converged"]` (user decision for 0.7.1).

- **mace-torch's ASE `MACECalculator` stress is wrong for partly periodic
  cells.** Measured 2026-12-04 (mace-torch 0.3.16, MACE-MH-1, CPU) on a Pt36
  slab with O and CO (`fcc111` vacuum 8 Å), `pbc=(True, True, False)`: every
  component of the ASE stress is the finite-difference stress `(1/V)
  dE/d(strain)` divided by the same factor, 23.3 (zz: -0.0159 vs -0.369 eV/Å³),
  i.e. it is normalised by another volume. With `pbc=True` on the same cell
  ASE, batch and finite difference agree. The torch-sim path
  (`MaceTorchSimModel`, batch mode) agrees with the finite difference in both
  cases, so batch-vs-ASE parity checks for MACE slabs must compare stress
  against finite differences, as `tests/gpu/tsubame_validation_070_batch.py` does.
  Not fixed here (upstream physics, invariant 1); report upstream before
  patching.

- **UMA's default is Nitro, which is TF32; `"high-precision"` is the FP32
  path.** Since 0.6.3 (fairchem-core 2.24) the kit passes `"nitro"`, and
  fairchem's own `"default"` is an alias of it. Nitro runs only `uma-s-1p2p1`
  on CUDA capability 8.x+ (2.27: only on a list of whole GPUs, no MIG slice) for a
  fixed composition/task/charge/spin; otherwise `_FallbackPredictor` warns and
  changes for good, to `"multigpu"` where Nitro cannot run and to `"batch"` on the
  CPU or for another system. fairchem-core did this itself up to 2.26; 2.27 raises
  instead, and renamed its modes: there `"high-precision"` selects Nitro at FP32
  level, so the kit passes the settings built by `inference_settings_<name>()`,
  which both versions have, and not the name. Up to 0.6.2 TF32 stayed opt-in
  because this package exists to compare models (turbo bought 5 % for 0.137 meV/atom on an H100); the user
  chose Nitro as the default for 0.6.3, so the docs now send comparisons and
  Hessians (Nitro has no double backward) to `"high-precision"`. Do not quietly
  revert either way. `"turbo"` was removed upstream and is refused before
  import with a pointer to `nitro`/`multigpu`. The preset names are validated
  in `backends/mlip/fairchem.py` before the checkpoint download; they are
  fairchem-core 2.24's names, which the kit keeps. Prove Nitro engaged by
  `calc.predictor.inference_settings.nitro` and the model class
  `UMANitroModel` (`tests/gpu/tsubame_validation_063_nitro.py`), not by the
  returned numbers. (fairchem 2.27 keeps Nitro in `calc.predictor._nitro`.)

- **UMA fine-tunes key the D3 policy by model name, not task.**
  `uma-s-1p2p1-ft-r2scan` (`omat` only, r²SCAN, not spin-polarized) and
  `uma-s-1p2p1-ft-d4rev` (`omol` only, ωB97M-D4rev) reuse a task name at a
  different level of theory, so `("uma", "omat")` would hand the r²SCAN model
  PBE D3 parameters. `FINE_TUNED_MODELS` / `_resolve_task` in
  `backends/mlip/fairchem.py` map each to its one task (`task="auto"`), refuse
  any other task before the download, and return the model name as the
  `dispersion.py` key. A new fine-tune needs its entry there plus a
  `dispersion.py` row and a `docs/models.md` row.

- **eSEN-30M-OMat cannot be added to the `uma` backend** (checked 2026-08-11, so
  it does not get re-investigated). `esen_30m_omat.pt` lives in the gated repo
  `facebook/OMAT24` and is a fairchem-core **1.x** checkpoint used through
  `OCPCalculator`. fairchem-core 2.21 has no eSEN architecture
  (`fairchem/core/models/` = allscaip, base, escaip, uma, utils) and
  `pretrained_mlip.available_models` lists only UMA plus OMol25/OC25/ODAC eSEN
  checkpoints. fairchem-core 1.10 pins `torch~=2.4`, `numpy<2` and
  `requires-python <3.13`, so it needs its own environment exactly like MACE —
  a deliberate decision, not a small addition. The OMat24 reference level is
  already reachable through MACE `medium-omat-0` and SevenNet `7net-omat`.

- **A variant selector that upstream ignores must never key the D3 table.**
  sevenn accepts `modal=` on a single-fidelity model, warns
  (`modal=... is ignored as model has no modal_map`), and drops it — so until
  0.5.2 `model="7net-0", modal="matpes_r2scan"` computed a PBE model and then
  added r2SCAN dispersion parameters. MACE has the mirror image: a head name a
  single-head checkpoint does not have. Both now resolve through `"auto"`
  (`_resolve_modal`, `_resolve_head`), the *resolved* value keys
  `dispersion.py`, and an explicit selector the model cannot use is an error.
  When adding a backend, ask what its variant selector does when the checkpoint
  has no variants — silently ignored is the dangerous answer.

- **cuequivariance is not safe to enable on the strength of an import.**
  Measured on a Tesla V100 (sm_70, cuequivariance 0.11.1, mace-torch 0.3.16):
  the import succeeds, `MACECalculator` builds, and the *first energy
  evaluation* raises `cudaErrorNoKernelImageForDevice` — the wheels ship
  kernels for newer architectures only. Separately, ACEsuit/mace#1298 reports
  cuequivariance returning +5500 eV against the plain model's -200 eV on a
  multi-head checkpoint without raising at all. `accelerator="auto"` therefore
  builds both models and compares them on a two-atom cell instead of trusting
  either signal; do not "simplify" it back into an import check. The failed
  attempt does not poison the CUDA context — the fallback calculator was
  verified to keep returning correct energies afterwards.
- **MACE-Polar's checkpoints need a package pip cannot resolve.** The published
  `polar-1-*` files unpickle classes from `graph_longrange`, which `mace-torch`
  does not depend on and which is not on PyPI: it is built from
  WillBaldwin0's `graph_electrostatics` repository, and the distribution it
  produces is named `graph_longrange`, not `graph_electrostatics` — pip rejects
  the `graph_electrostatics @ git+…` spelling outright, so the documented
  command passes the bare URL. PyPI forbids direct references in uploaded
  metadata, so this can never become an extra here; `_DIRECT_INSTALLS` in
  `errors.py` exists to name it anyway, and `_require_polar_runtime()` checks
  for it before the download. Left alone the failure is `ModuleNotFoundError:
  No module named 'graph_longrange'` from inside `torch.load`, naming neither
  MACE nor this package (ACEsuit/mace#1408).

- **MACE accepts an unknown `head` and computes anyway.** `MACECalculator` logs
  `Head <x> not found in available heads [...], defaulting to the last head` and
  returns energies from that head — a typo yields a plausible number at the
  wrong level of theory, the same failure shape as fairchem's silent
  `charge=0`/`spin=1`. `backends/mlip/mace.py` therefore validates the head
  against `MH1_HEADS` before the download, and against the loaded checkpoint's
  `available_heads` afterwards. `MH1_HEADS` was read out of the shipped
  `mace-mh-1.model`; it deliberately differs from the model card, which lists an
  `rgd1_b3lyp` head the checkpoint does not carry.

- **sevenn 0.12.1** printed `cueq / <bool> / flash / <bool>` from
  `SevenNetCalculator.__init__`, and `sevennet.py` filtered exactly those lines.
  0.13 removed the prints, so with `sevenn>=0.13` the filter was dead code and
  is gone as of 0.4.0. It also prints `Converting model backend...` per
  calculator; that one is informative and is left alone.
- **RPBE's D3 parameters carry no citation.** In the reference parameter tables
  (`dftd3/simple-dftd3`), `rpbe` is one of a handful of entries whose `d3.bj`
  and `d3.zero` rows have no `doi=`, unlike `pbe` and `revpbe`. Its BJ `a1` is
  0.182 against PBE's 0.4289, which makes the correction turn on at much shorter
  range. Combined with D3's unscreened metal C6 that produces very large
  molecule-metal corrections. Do not "fix" this by substituting another
  functional's parameters — that silently renames the method.

- **orb-models pins `dm-tree==0.1.8`, and that is the whole Python-version
  story.** dm-tree 0.1.8's newest wheels are cp312 on every platform, so on
  3.13+ pip falls into a source build that needs a C++ toolchain and a CMake old
  enough to accept the project (orbital-materials/orb-models#168; the pin itself
  came from orbital-materials/orb-models#78). Nothing about the model is
  3.12-only: orb-models uses exactly `tree.flatten` and `tree.map_structure`,
  dm-tree 0.1.10 ships cp313 and cp314 wheels, and OrbMol-v2 on 3.13 with
  dm-tree 0.1.10 reproduced all sixteen 3.12 reference energies to the last
  digit. pip has no dependency-override mechanism and PyPI forbids direct
  references in uploaded metadata, so this cannot be fixed in our metadata —
  the README documents `uv pip install --override` instead. Do not fork
  orb-models for one line.

- **OrbMol-v2 cannot run on MPS, and the reason is three deep.** Graph
  construction defaults to `knn_alchemi`, which goes through `nvalchemiops` and
  NVIDIA Warp; Warp has no Metal backend and raises `Unsupported Torch device
  type mps`. The legacy fallbacks do not rescue it — `knn_brute_force` builds
  the neighbor list in float64, which MPS cannot hold, and `knn_scipy` rejects
  any non-CPU device itself. Measured on Apple Silicon, all three. There is also
  a loader trap: `pretrained.orbmol_v2(device=...)` calls `model.cuda(device)`
  for anything that is not CPU, so even `device="mps"` fails before the graph.
  `resolve_device(..., allow_mps=False)` is therefore correct here, per
  invariant 6 — do not flip it without re-measuring all three paths.

- **`orb` deliberately loads one checkpoint.** `ORB_PRETRAINED_MODELS` carries
  the Orb-v3 OMat/MPA models, Orb-v2, the D3-trained `orb-d3-*` variants and
  OrbMol-v1 as well. Each is a different reference level — `orb-d3-v2` is
  trained *on* D3-corrected targets and would belong in the ⛔ tier for a
  different reason than OrbMol-v2 — so adding one means adding its
  `dispersion.py` row and `docs/models.md` row together. Until then an
  unsupported name is a `ValueError`, not a pass-through.

- **MatGL exposes TensorNet and provisional gradient-corrected CHGNet MatPES.**
  `matgl-chgnet` requires the audited MatGL 4.0.3 source, defaults to frozen HF
  revisions, and removes only the three-body geometry `no_grad()` block on the
  loaded instance. This explicitly authorized temporary exception must be
  replaced after validation of upstream retrained checkpoints, with release
  notes recording changed weights and behavior. Do not silently accept a new
  source or globally patch MatGL. M3GNet remains deferred due to pruned-to-parent
  bond indexing. See `docs/matgl-validation.md` before changing either path.

- **MatGL 4.0.3 treats partial PBC as fully nonperiodic** on its usual graph
  conversion path. `_matgl_pbc.py` uses ASE neighbor lists and lattice image
  offsets for partial/nonperiodic inputs. Keep `atoms.pbc`, positions and cell
  unchanged. Complete missing nonperiodic cell vectors only internally; this
  also permits torch-dftd E/F calculations, but stress requires a real 3D cell.
  Do not replace partial PBC with `pbc=True` or expose stress normalized by an
  artificial completed volume. The adapter applies only to MatGL backends.

- **eSEN OMol25 is separate from UMA and legacy OMat.** `esen` accepts the three
  OMol25 registry checkpoints, defaults to `esen-sm-conserving-all-omol`, fixes
  task to omol and defaults inference_settings to batch. Its `esen` extra shares
  fairchem-core with UMA and `all`; D3 is refused for the OMol reference level.

- Since 0.5.10, UMA/eSEN omol and molecular MACE use an instance-local
  validation subclass: explicit charge/multiplicity is required, with integer
  and electron-count checks before inference and cache reuse. Do not restore
  upstream's neutral-singlet fallback. MACE custom info_keys are respected.
- MACE-OMOL-0 has its own upstream loader/head; never route it through mace_mp
  or pass a second head argument to mace_omol. MACE-POLAR-1 names the medium
  checkpoint; explicit small/medium/large names remain available.
- PySCF may retain an energy-only SCF and its stream until forces or reset.
  All structure/state changes invalidate it; failures must close the stream.
- External DFT configs reject unknown envelope/profile keys; QE namelists use
  ASE's supported-key table. Do not silently drop an unknown YAML field.

## 0.6.0 review invariants

- Root README is an entry point; detailed usage belongs under docs/. MLIP uses
  keyword arguments; only DFT takes config=. Do not invent model defaults or
  dispersion policies when moving text: backend code and docs/models.md are authoritative.
- Molecular cache snapshots must be independent of Atoms.info's mutable arrays.
  Compare numeric effective states before returning cached properties; preserve
  scalar multiplicity semantics, NumPy integers and MACE custom info_keys.
- Checkpoint callbacks save the current callback orbitals, not mf.mo_* (which
  can still hold the previous iteration). Never suppress checkpoint write errors.
  Physics/basis metadata is captured at computation time, never synthesized from
  a later state's settings. Density projection uses the new AO overlap metric.
- Diagnostics survive SCF/derivative errors; results and live SCF resources do not.
  GPU Newton needs target-device initial MOs and upstream orthogonalization.
- Hessian auxbasis_response is an integer 0/1/2, not a Boolean. Record upstream
  hybrid correction steps and grid-response differences. Direct-upstream agreement
  is separate from CPU/GPU parity and finite-difference convergence tests.


## CP2K invariants

- CP2K construction starts a shell. Use close() or with; never imply that factory
  creation is side-effect-free. Keep CP2K import inside create_calculator().
- Charge/multiplicity/uks are YAML-only (option b). Optional atoms.info charge/spin
  must match explicit non-null YAML values; info spin is multiplicity. Check
  before cached properties and direct calculate, not only inside calculate.
  Multiplicity > 1 enables unspecified/null uks; explicit False is an error.
  ASE 3.28 calculate releases force env on numbers changes only (293–297).
- ASE 3.28 requires cp2k_shell in the command (cp2k.py:536); downloaded PyPI
  3.29.0 removes the assert (533–539). Gate the check at 3.29.0.
- Use absolute directory and slash-free label cp2k. ASE combines them for
  .inp/.out and GLOBAL/PROJECT. Data paths must be absolute because the shell
  inherits Python cwd. Templates must handle any additional file references.
- ASE equates free_energy and energy even with smearing, always requests stress
  (disabled analytical stress can yield zeros/errors), and auto Poisson handles
  nonperiodic inputs only. Partial PBC needs explicit template Poisson settings.
  Do not duplicate ASE-generated keywords; GLOBAL/PROJECT is always generated.
  See docs/cp2k.md for source evidence and examples. Real CP2K validation is pending.
