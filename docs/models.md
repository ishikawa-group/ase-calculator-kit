# Models, training data, and dispersion policy

This table is the human-readable form of the dispersion (D3) policy encoded in
[`src/ase_calculator_kit/dispersion.py`](../src/ase_calculator_kit/dispersion.py). **The two
must be kept in sync** — if you change one, change the other.

It records, for each model / task / modal: the training dataset, the DFT level
(exchange–correlation functional) it was trained at, whether that functional
already accounts for dispersion, and what `get_calculator(..., dispersion=True)`
does as a result.

Why this matters: adding a Grimme-D3 correction on top of a model whose training
functional *already* includes dispersion would **double-count** the van-der-Waals
interaction and give wrong energies. So such models reject `dispersion=True`.

## Dispersion policy table

| Model / task | Training dataset | DFT level (functional) | Dispersion in training? | `dispersion=True` behavior |
|---|---|---|---|---|
| **CHGNet** `default` / `0.3.0` / `0.2.0` | MPtrj | PBE+U | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **CHGNet** `r2scan` | MP-R2SCAN transfer-learning | r2SCAN | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **TensorNet** `matpes-pbe` | MatPES (MatGL PyG) | PBE, no Hubbard U | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **TensorNet** `matpes-r2scan` | MatPES (MatGL PyG) | r2SCAN | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **MatGL CHGNet** `matpes-pbe` | MatPES (temporary gradient correction; not retrained) | PBE, no Hubbard U | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **MatGL CHGNet** `matpes-r2scan` | MatPES (temporary gradient correction; not retrained) | r2SCAN | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **MACE** `omat_pbe` (MH-1 default) | OMat24 replay (10% of the pre-training set) | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **MACE** `mp_pbe_refit_add` | MPtrj | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **MACE** `oc20_usemppbe` | OC20 (2M subsample) | PBE, as stated by the MACE-MH-1 paper — see the note below | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **MACE** `matpes_r2scan` | MatPES | r2SCAN (no Hubbard U) | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **MACE** `omol` | OMol25 (1% subsample) | ωB97M-VV10 | ✓ yes (VV10 nonlocal) | ⛔ error (double-counting) |
| **MACE** `spice_wB97M` | SPICE-1 | ωB97M-D3(BJ) | ✓ yes (D3(BJ) included) | ⛔ error (double-counting) |
| **MACE** `medium-omat-0` / `small-omat-0` (MACE-OMAT-0) | OMat24 | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **MACE** `medium-mpa-0` | MPtrj + sAlex | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **MACE** `mace-matpes-pbe-0` | MatPES | PBE | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **MACE** `mace-matpes-r2scan-0` | MatPES | r2SCAN | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **MACE** `omol-0` (MACE-OMOL-0) | OMol25 | ωB97M-V | ✓ yes (VV10 nonlocal) | ⛔ error (double-counting) |
| **MACE** `polar-1-s` / `polar-1-m` / `polar-1-l` (MACE-Polar) | OMol25 | ωB97M-V | ✓ yes (VV10 nonlocal) | ⛔ error (double-counting) |
| **MatterSim** `default` / `1M` / `5M` | MatterSim set (MPtrj + T/P-sampled structures) | PBE | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **NequIP OAM** `S` / `M` / `L` / `XL` | OMat24 pre-training + sAlex / MPTrj fine-tuning | PBE(+U)-level materials data | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **OrbMol** `orbmol-v2` | OMol25 + OPoly26 | ωB97M-V | ✓ yes (VV10 nonlocal) | ⛔ error (double-counting) |
| **SevenNet** `mpa` | MPtrj + sAlex | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **SevenNet** `omat24` | OMat24 | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **SevenNet** `matpes_pbe` | MatPES | PBE | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **SevenNet** `oc20` | OC20 | RPBE | ✗ none | ✅ allowed — D3 `xc=rpbe` |
| **SevenNet** `oc22` | OC22 | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **SevenNet** `default` (single-fidelity, e.g. 7net-0) | MPtrj etc. | PBE | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **SevenNet** `7net-omat` / `sevennet-omat` (single-fidelity) | OMat24 | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **SevenNet** `matpes_r2scan` | MatPES | r2SCAN | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **SevenNet** `mp_r2scan` | Materials Project r2SCAN | r2SCAN | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **SevenNet** `pet_mad` | MAD | PBEsol | ✗ none | ✅ allowed — D3 `xc=pbesol` |
| **SevenNet** `omol25_low` / `omol25_high` | OMol25 (low-spin / high-spin) | ωB97M-V | ✓ yes (VV10 nonlocal) | ⛔ error (double-counting) |
| **SevenNet** `spice` | SPICE | ωB97M-D3(BJ)/def2-TZVPPD | ✓ yes (D3(BJ) included) | ⛔ error (double-counting) |
| **SevenNet** `qcml` | QCML | PBE0 + MBD-NL | ✓ yes (MBD-NL many-body) | ⛔ error (double-counting) |
| **SevenNet** `odac23` | ODAC23 | PBE-D3 | ✓ yes (D3 included) | ⛔ error (double-counting) |
| **eSEN** `omol` (all three OMol25 checkpoints) | OMol25 | ωB97M-V | ✓ yes (VV10 nonlocal) | ⛔ error (double-counting) |
| **UMA** `omat` | OMat24 | PBE+U | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **UMA** `oc20` | OC20 | RPBE | ✗ none | ✅ allowed — D3 `xc=rpbe` |
| **UMA** `oc22` | OC22 | PBE(+U) | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **UMA** `oc25` | OC25 | RPBE+D3(zero) | ✓ yes (D3 included) | ⛔ error (double-counting) |
| **UMA** `omol` | OMol25 | ωB97M-V | ✓ yes (VV10 nonlocal) | ⛔ error (double-counting) |
| **UMA** `odac` | ODAC23 | PBE-D3 | ✓ yes (D3 included) | ⛔ error (double-counting) |
| **UMA** `omc` | OMC25 | PBE+D3 | ✓ yes (D3 included) | ⛔ error (double-counting) |
| **UMA** `uma-s-1p2p1-ft-r2scan` (omat task only) | MAD-1.6 | r²SCAN (not spin-polarized) | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **UMA** `uma-s-1p2p1-ft-d4rev` (omol task only) | OMol25-4M relabelled | ωB97M-D4rev | ✓ yes (D4rev included) | ⛔ error (double-counting) |
| **UnifyMLIP** `pbe` (recorded functional) | MatPES, or the user's fine-tuning set | PBE | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **UnifyMLIP** `pbe+u` (recorded functional) | the user's fine-tuning set | PBE+U | ✗ none | ✅ allowed — D3 `xc=pbe` |
| **UnifyMLIP** `r2scan` (recorded functional) | MatPES, or the user's fine-tuning set | r2SCAN | ✗ none | ✅ allowed — D3 `xc=r2scan` |
| **UnifyMLIP** `dispersion-included` (any recorded functional that names a dispersion term) | the user's fine-tuning set | e.g. PBE+D3(BJ), PBE+TS, optB88-vdW | ✓ yes (named in the functional) | ⛔ error (double-counting) |

Legend: ✅ allowed (auto `xc`) · ⚠️ unverified (refused by default, override with an
explicit `dispersion_xc`) · ⛔ always refused (model already includes dispersion).

Every model/task/modal listed above is verified, so no row currently sits in the
⚠️ tier. The tier is not dead: anything *not* in this table — a modal added by a
future upstream release, for instance — lands there and is refused by default.

## Notes

- **Mechanism.** When allowed, the D3 correction is applied as
  `SumCalculator([base_model, TorchDFTD3Calculator(damping="bj", xc=<above>,
  cutoff=14.0, cutoff_smoothing="poly")])`
  via [`torch-dftd`](https://github.com/pfnet-research/torch-dftd). Energies,
  forces, and stress are summed.
- **Numerics follow PFP, not torch-dftd.** `cutoff=14.0` Å and
  `cutoff_smoothing="poly"` are the settings PFP v7.0.0+ uses; torch-dftd's own
  defaults are 95 Bohr (50.3 Å) and no smoothing. Matlantis published the
  validation for the shorter cutoff: an MAE of 0.0024 eV on the Wellendorff
  adsorption benchmark — negligible next to the 0.01 eV scale — with the 90th
  percentile of COD unit-cell-volume error unchanged, in exchange for roughly
  three times the reachable system size. `"none"` smoothing was a PFP bug fixed
  in v7.0.0, and leaves a discontinuous force at the cutoff radius. Since this
  package exists to compare models, its D3 term should be the *same* quantity
  PFP adds. Override with `dispersion_cutoff=` / `dispersion_cutoff_smoothing=`
  — pass `50.3` and `"none"` to reproduce a dataset built on torch-dftd's
  defaults. `cnthr` is left alone; torch-dftd clamps it to `cutoff`.
- **`xc` choice.** D3 parameters depend on the functional, so the default `xc`
  matches the model's training functional. Override with `dispersion_xc="..."`.
- **Override / escape hatch.** For a model/task *not listed above*, passing an
  explicit `dispersion_xc` (e.g. `dispersion_xc="pbe"`) acknowledges you have
  checked the functional yourself and unlocks the correction. The
  *already-includes-dispersion* rows cannot be overridden — remove
  `dispersion=True` instead.
- **MACE-MH-1 heads.** MH-1 is one checkpoint with six readout heads, and the
  head *is* the level of theory — the same structure returns PBE, r2SCAN or
  ωB97M energies depending on which one is selected. The names above are read
  back from the shipped `mace-mh-1.model` file (`available_heads`), not from the
  model card: the card advertises an `rgd1_b3lyp` head, and the published
  checkpoint carries `mp_pbe_refit_add` in its place. This matters because MACE
  does **not** reject an unknown head — it logs a warning and quietly computes
  with the last head in the file — so `get_calculator("mace", head=...)`
  validates the name itself and raises instead.
- **Single-head MACE checkpoints are keyed by model, not head.** MACE-OMAT-0 and
  friends carry one head called `Default`, so there is nothing to select and the
  functional is a property of the whole checkpoint. `head="auto"` (the default)
  passes no head for those, and the model name keys the rows above. The same
  applies to **SevenNet** single-fidelity models such as `7net-omat`, which take
  no `modal`.
- **MACE and D3.** The MH-1 authors evaluate their PBE-trained heads with
  torch-dftd D3(BJ) using the PBE parametrisation and run the OMol head with no
  added dispersion ([arXiv:2510.25380](https://arxiv.org/abs/2510.25380),
  "Dispersion corrections (D3)"), which is exactly the policy above.
- **MACE `oc20_usemppbe` is the one row that follows the model paper rather than
  the dataset.** The MH-1 paper describes this head as OC20 "computed at the PBE
  level", while OC20 as published is RPBE — which is what the **SevenNet**
  `oc20` and **UMA** `oc20` rows use. The head name also says it is referenced
  to MP's PBE data. We follow the model's own paper here, because the D3 term
  should match what the head reproduces; pass `dispersion_xc="rpbe"` to follow
  the dataset convention instead.
- **NequIP OAM.** OAM (S/M/L/XL) is trained on PBE(+U)-level materials data
  (OMat24 pre-training + sAlex / MPtrj fine-tuning) and does not include
  dispersion, so D3 with `xc=pbe` is applied.
- **CHGNet** is keyed by the model name: the MPtrj checkpoints `0.3.0`/`0.2.0`
  are PBE (`xc=pbe`), while the `r2scan` transfer-learning checkpoint is r2SCAN
  (`xc=r2scan`).
- **r2SCAN models** (CHGNet `r2scan`, SevenNet `matpes_r2scan`) use D3(BJ) with
  `xc=r2scan`, which torch-dftd supports.
- **ωB97M-V** is a range-separated hybrid with the VV10 nonlocal correlation term,
  which already captures long-range dispersion; adding D3 would double-count it.
- **Molecular tasks are all in the ⛔ tier.** Molecular reference datasets are
  almost always dispersion-corrected, each in a different way: OMol25 through
  VV10, SPICE through an explicit D3(BJ) term, QCML through MBD-NL, and the
  molecular-crystal / MOF sets (OMC25, ODAC23) through PBE+D3. None of them may
  take another D3 correction, and because the ⛔ tier cannot be overridden, a
  stray `dispersion_xc=` cannot re-enable one either.
- **OrbMol-v2** is the only orb-models checkpoint this package loads, so the
  model name keys its row. It is trained on OMol25 *and* OPoly26 at
  ωB97M-V/def2-TZVPD — the same functional as UMA's `omol` task and SevenNet's
  `omol25_*` modals, so it sits in the same ⛔ tier for the same reason. What it
  adds is long-range electrostatics: a latent per-atom charge head constrained
  to the system's total charge, plus a Coulomb term that is a bare 1/r sum for
  isolated systems and particle mesh Ewald for periodic ones. Those per-atom
  charges are emergent — upstream trained against energies and forces only and
  says the values should be treated with caution — so read them as a
  decomposition, not a population analysis. The Ewald convention also means a
  **charged** molecule in a periodic box is computed against a neutralizing
  background and is not comparable with the same ion at `pbc=False`; measured
  here, acetate⁻ in a 14 Å box sat 1.45 eV below its isolated counterpart while
  neutral molecules moved by under 3 meV.
- **`omol25_low` vs `omol25_high`** select the *spin state*, not the accuracy:
  SevenNet trains the low-spin and high-spin OMol25 configurations as separate
  tasks (low-spin organometallics are oversampled 5×). Both are ωB97M-V.
- **MACE-Polar is loaded by a different upstream function.** `polar-1-s` /
  `polar-1-m` / `polar-1-l` are electrostatics foundation models and come from
  `mace_polar`, not `mace_mp`; `get_calculator("mace", model="polar-1-m")`
  switches on the name. They carry one head, so — like MACE-OMAT-0 — the model
  name keys the row above. Their OMol25 reference is the same ωB97M-V as the
  MH-1 `omol` head, which is why they sit in the ⛔ tier: the nonlocal VV10 term
  is already there. Alongside energy, forces and stress they put a dipole moment
  (non-periodic cells only), partial charges, spins and an electrostatic energy
  breakdown into `calc.results` — not into `implemented_properties`, so ASE's
  own getters do not reach them — and they read an applied field from
  `atoms.info["external_field"]`. They also need `graph_longrange`, which is
  built from the `graph_electrostatics` repository rather than published on
  PyPI; see the README's "MACE-Polar" section.
- **Charge and spin.** UMA's `omol` head, the MACE-Polar checkpoints and
  OrbMol-v2 all read a total charge and spin multiplicity, from
  `atoms.info["charge"]` and `atoms.info["spin"]`; MACE-Polar reads
  `atoms.info["external_field"]` as well. UMA and MACE-Polar substitute a
  neutral closed-shell system (and, for MACE-Polar, a zero field) without
  raising when the keys are absent; **OrbMol-v2 raises instead**, which is the
  behavior the other two should have. SevenNet has no charge/spin input at all,
  so its molecular modals cannot describe ions or a chosen open-shell state.
  See the README's "Molecular systems" section.
- **UnifyMLIP is keyed by the functional recorded with the model, not by a
  model name.** A UnifyMLIP model is whatever the user fine-tuned, so its level
  of theory follows its data: UnifyMLIP names the functional from the DFT
  settings (for VASP, from `GGA`, `METAGGA`, `LDAU`, `IVDW` ...) and stores it in
  the model folder. `get_calculator("unifymlip", model=...)` reads that name
  after loading the model. `PBE`, `PBE+U` and `r2SCAN` get their D3
  parameters. A name that carries a dispersion term — `+D2`, `+D3`, `+D3(BJ)`,
  `+D4`, `+TS`, `+MBD`, a `vdW` functional, a `-V` (VV10) functional — is in
  the ⛔ tier under the one key `dispersion-included`: the model was fitted to
  energies that contain dispersion, so it already reproduces it. Any other
  functional (RPBE, PBEsol, HSE06 ...), and a model folder with no recorded
  functional, is in the ⚠️ tier and needs an explicit `dispersion_xc`.
  UnifyMLIP's own `functional=` option is refused here, so the recorded name
  cannot be replaced.
- These functional assignments reflect the datasets as of mid-2026; if upstream
  retrains a task at a different level, update both this table and `dispersion.py`.
