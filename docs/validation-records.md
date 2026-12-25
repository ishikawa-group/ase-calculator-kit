# Validation records

Measured agreement behind each release that changed numerics. Older results
are in [validation history](validation-history.md).

## 0.7.2 torch-sim 0.7 (TSUBAME4 H100)

Run on 2026-12-25 on TSUBAME4's interactive queue (an NVIDIA H100 MIG slice
shared with other jobs) with torch-sim 0.7.0 and
[tsubame_validation_070_batch.py](../tests/gpu/tsubame_validation_070_batch.py):
the same structures, gates and relaxations as in
[0.7.0](#070-batch-mode-tsubame4-h100).

| Environment | Packages |
|---|---|
| UMA, eSEN, MatterSim, NequIP | torch 2.13.0, nvalchemi-toolkit-ops 0.6.0, fairchem-core 2.27.0, mattersim 1.2.5, nequip 0.18.0, ASE 3.30.0 |
| SevenNet | torch 2.8.0, nvalchemi-toolkit-ops 0.4.1, sevenn 0.13.0, flashtp-e3nn 0.1.0, ASE 3.30.0 |
| MACE | torch 2.13.0, nvalchemi-toolkit-ops 0.6.0, mace-torch 0.3.16, ASE 3.28.0 |

| Backend | Configuration | max ΔE (eV/atom) | max ΔF (eV/Å) | max Δσ (eV/Å³) | Relaxed (max ASE fmax) |
|---|---|---:|---:|---:|---|
| `sevennet` | 7net-omni `matpes_pbe` + D3 | 9.5e-6 | 1.7e-3 | 7.2e-7 | 5/5 (0.047) |
| `sevennet` | 7net-omni `mpa` | 9.8e-6 | 1.6e-3 | 6.3e-7 | 5/5 (0.049) |
| `sevennet` | 7net-omat | 1.0e-5 | 1.8e-3 | 8.3e-7 | 5/5 (0.049) |
| `uma` | uma-s-1p2p1 `omat` + D3 | 1.8e-5 | 3.0e-3 | 2.0e-6 | 5/5 (0.048) |
| `uma` | uma-s-1p2p1 `oc20` + D3 (zero) | 1.0e-6 | 1.5e-4 | 1.8e-7 | 5/5 (0.047) |
| `uma` | uma-s-1p2p1 `omol` | 3.2e-5 | 1.8e-6 | — | 6/6 (0.044) |
| `esen` | esen-sm-conserving-all-omol | 3.7e-5 | 3.2e-6 | — | 6/6 (0.044) |
| `mattersim` | 1M + D3 | 3.9e-7 | 3.8e-4 | 1.4e-6 | 3/4 (0.049) |
| `mattersim` | 5M | 7.8e-7 | 3.7e-4 | 2.1e-6 | 3/4 (0.050) |
| `nequip` | OAM-L + D3 | 3.8e-7 | 4.4e-5 | 2.1e-7 | 5/5 (0.049) |
| `mace` | MACE-MH-1 `omat_pbe` + D3 | 7.4e-9 | 3.6e-7 | 2.4e-7 | 5/5 (0.049) |
| `mace` | MACE-OMOL-0 | 0 | 5.3e-15 | — | 6/6 (0.044) |
| `mace` | MACE-POLAR-1 (medium) | 2.3e-13 | 5.8e-13 | — | 6/6 (0.044) |

- MatterSim's Pt slab with O and CO did not converge: it ended with NaN
  positions, the upstream failure recorded for [0.7.1](#071-batch-size-tsubame4-h100),
  and was reported as not converged.
- orb was not run: it stays on torch-sim 0.6.0.
- With torch-sim 0.7.0, fairchem-core 2.24.0 failed on every periodic structure,
  and with 0.6.2 fairchem-core 2.27.0 failed on every batch.

**UMA's layers on fairchem-core 2.27.0** (`tsubame_profile_070_batch.py --parts
mole`, 37-atom slabs, time per structure). Energies and forces differ from
upstream's by no more than a few times upstream's own rerun:

| Structures | Kit's split | Upstream |
|---:|---:|---:|
| 8 | 27.0 ms | 26.8 ms |
| 32 | 19.8 ms | 34.5 ms |
| 64 | 19.6 ms | 49.2 ms |
| 128 | 19.2 ms | 49.8 ms |

**UMA's ASE calculators on fairchem-core 2.27.0.** One default calculator took a
Pt12 slab, the slab with CO, CO alone and the slab again on the MIG slice, where
fairchem 2.27 has no Nitro. It changed to `"multigpu"` and then to `"batch"`,
and agreed with a `"batch"` calculator within 2.3e-4 eV/atom and 1.5e-3 eV/Å (`"multigpu"` is TF32), then 1e-7 and 2e-6.
The slow CPU tests of UMA and eSEN passed (12 of 12; 3 failed before the change).
**Not run:** Nitro on a whole GPU with 2.27.

## 0.7.1 batch size (TSUBAME4 H100)

Run on 2026-12-24 and 2026-12-25 on TSUBAME4 `gpu_h` (an NVIDIA H100 MIG
3g.47gb slice), on shared nodes with load averages of 60 to 170. SevenNet is
`7net-omni`, `matpes_r2scan`, with D3 and FlashTP. The cap is 70 % of the free
memory, about 31 GB.

**Cause.** With 0.7.0, 24 repeated searches on four adsorption systems chose 32
structures or fewer in 14 cases and a single one in 5, although 64 to 256
fitted. The repeats share processes and nodes, so this is not a failure rate.
Garbage collection took 0 ms in the slow calls; they coincided with a loaded
CPU. The effect in full relaxations of 128 structures (time per structure):

| System | Automatic choice (whole input or largest that fits) | 16 | 4 |
|---|---:|---:|---:|
| H2O on Cu(211), 27 atoms | 205-243 ms (128) | 277 ms | 732 ms |
| HCOOH on MgO(001) with a vacancy, 68 atoms | 606-655 ms (64) | 715 ms | 1246 ms |

**Rules compared** on the same 23 timing curves of H2O on Cu(211), as the time
lost against the fastest size:

| Rule | Mean | Worst |
|---|---:|---:|
| 0.7.0: stop when a doubling is not 3 % faster | 16.8 % | 78.9 % |
| the same, forgiving one slow size | 2.5 % | 34.7 % |
| time every size, take the fastest | 0.2 % | 5.6 % |
| largest that fits (0.7.1) | 0 % | 0 % |

**Other models**, time per structure at the largest size against the best one
(one pass each):

| Model | Structure | Best | Largest that fits |
|---|---|---:|---:|
| MACE | 38-atom slab | 8.73 ms (32) | the same |
| MACE | 98-atom slab | 22.52 ms (16) | the same |
| MatterSim | 38-atom slab | 1.48 ms (256) | the same |
| MatterSim | 98-atom slab | 3.83 ms (128) | the same |
| UMA `oc20` | 38-atom slab | 11.65 ms (64) | 12.04 ms (512) |
| UMA `oc20` | 98-atom slab | 30.25 ms (64) | 30.67 ms (256) |
| UMA `omol` | ethanol | 2.88 ms (256) | 3.26 ms (2048) |

**Final code.** Twelve searches in one process on each of four systems all gave
the same size: 256 (Cu(211), 27 atoms), 128 (two TiO2(110) systems, 40 and 42
atoms) and 64 (MgO(001), 68 atoms). A search took 6-16 s the first time in a
process, model warm-up included, and 1-3 s after that. All 432 candidates of
H2O on Cu(211) relaxed at 256 per batch in 96 s, and all 664 of COOH on
TiO2(110) at 128 in 363 s; every one converged, with a peak of 25.0 and 21.6 of
46 GB. On 38-atom Pt(111) + CO slabs the search chose 512 for UMA (about 13 s),
256 for MatterSim and 32 for MACE. NequIP, eSEN and orb were not measured.

The memory of a model's first call is not read. UMA held 1.5 GB in that call and
0.1 GB in the next: with a cap of 2.8 GB the search for a relaxation ended at
one structure when it was read, and at 16 when it was not. Of the final-code
runs, the COOH relaxation and the MatterSim search came just before that last
change and were not repeated. A `batch_md` run of 100 HCOOH structures
(20 steps, 64 per batch) finished with finite results.

**NaN positions with MatterSim.** 150 rattled Pt(111) + CO slabs were relaxed to
0.05 eV/Å in at most 100 steps, several times per setting:

| Setting | Ended with NaN positions | of them reported converged |
|---|---:|---:|
| 0.7.0, L-BFGS, batch 16 or 150, with or without D3 | 21-24 | all |
| 0.7.0, FIRE, batch 150 | 44 | not counted |
| 0.7.1, L-BFGS, `pbc` with or without the slab normal | 18-22 | 0 |
| 0.7.1, L-BFGS, bare slab | 0 | - |

ASE's L-BFGS with the same model relaxed all 12 failing structures it was given.
MACE, UMA and SevenNet relaxations in this section stayed finite.

## 0.7.0 batch mode (TSUBAME4 H100)

Run on 2026-12-04 at commit `239f6b4` with
[tsubame_validation_070_batch.py](../tests/gpu/tsubame_validation_070_batch.py) on
TSUBAME4 `gpu_h` (an **NVIDIA H100 MIG 3g.47gb** slice), as five jobs, plus
[tsubame_profile_070_batch.py](../tests/gpu/tsubame_profile_070_batch.py)
(`planner` part) as a sixth; every record is in the
[machine-readable summary](validation-0.7.0.json). The MOLE split's GPU timing
(`mole`, at `adac0d7`) and its CPU comparison (`mole_exact`, at `5e2bbd0`)
ran on earlier commits with the same MOLE code. Of the later commits on the
release branch, two change code: `5114c02`, how the batch size is reused,
whose planner was measured again in one job
([below](#planner-at-5114c02)), and the next one, which takes the largest
size within 2 % of the fastest instead of the smallest (user decision; not
measured on a GPU). The other records were not rerun.

| Environment | Packages |
|---|---|
| main (SevenNet, UMA, eSEN, MatterSim, NequIP) | Python 3.12.11, torch 2.13.0, torch-sim 0.6.2, nvalchemi-toolkit-ops 0.5.0, sevenn 0.13.0, flashtp-e3nn 0.1.0, fairchem-core 2.24.0, mattersim 1.2.5, nequip 0.18.0, torch-dftd 0.5.3, ASE 3.28.0 |
| orb | Python 3.12.11, torch 2.15.0, torch-sim **0.6.0**, nvalchemi-toolkit-ops 0.3.1, orb-models 0.7.0 |
| mace | Python 3.12.11, torch 2.15.0, torch-sim 0.6.2, mace-torch 0.3.16, torch-dftd 0.5.3 |

### Batch against ASE

Each configuration built `get_batch_calculator(...)` and `get_calculator(...)`
with the same arguments and compared them per structure. Materials set: a
rattled Cu32 bulk; a Pt36 `fcc111` (3×3×4, vacuum 8 Å) slab with O and CO and
its bottom two layers fixed, `pbc=(True, True, False)`; rattled NaCl16;
sheared Si16; and a gas-phase H2O. Molecular set: H2O, OH⁻, OH (doublet), NH4⁺,
O2 (triplet), CH4, each with `atoms.info` charge and multiplicity. Gates:
1e-4 eV/atom (or two float32 spacings of the total energy per atom, where that
is larger), 5e-3 eV/Å, 1e-3 eV/Å³. `batch_relax` (FIRE, `fmax=0.05`) had to
converge, the ASE calculator had to agree that the relaxed forces are below
0.06 eV/Å, and fixed atoms had to stay within 1e-5 Å (they moved at most
3.3e-7 Å, float32 round-off). `batch_md` (50 Langevin steps at 300 K) is a
smoke test only: finite energies and 0 < T < 3000 K.

| Backend | Configuration | max ΔE (eV/atom) | max ΔF (eV/Å) | max Δσ (eV/Å³) | Relaxed (max ASE fmax) |
|---|---|---:|---:|---:|---|
| `sevennet` | 7net-omni `matpes_pbe` + D3 | 9.5e-6 | 1.7e-3 | 8.3e-7 | 5/5 (0.047) |
| `sevennet` | 7net-omni `mpa` | 9.4e-6 | 1.6e-3 | 6.3e-7 | 5/5 (0.047) |
| `sevennet` | 7net-omat | 1.0e-5 | 2.0e-3 | 8.0e-7 | 5/5 (0.049) |
| `uma` | uma-s-1p2p1 `omat` + D3 | 1.9e-5 | 3.0e-3 | 1.9e-6 | 5/5 (0.048) |
| `uma` | uma-s-1p2p1 `oc20` + D3 (zero) | 1.1e-6 | 1.6e-4 | 2.2e-7 | 5/5 (0.050) |
| `uma` | uma-s-1p2p1 `omol` | 3.2e-5 | 2.1e-6 | — | 6/6 (0.044) |
| `esen` | esen-sm-conserving-all-omol | 3.7e-5 | 4.8e-6 | — | 6/6 (0.044) |
| `mattersim` | 1M + D3 | 1.6e-6 | 4.3e-4 | 2.9e-6 | 4/4 (0.049) |
| `mattersim` | 5M | 7.8e-7 | 4.3e-4 | 2.1e-6 | 4/4 (0.049) |
| `nequip` | OAM-L + D3 | 2.2e-7 | 6.7e-5 | 2.8e-7 | 5/5 (0.046) |
| `mace` | MACE-MH-1 `omat_pbe` + D3 | 7.9e-9 | 2.2e-7 | 2.5e-7 | 5/5 (0.049) |
| `mace` | MACE-OMOL-0 | 0 | 5.3e-15 | — | 6/6 (0.044) |
| `mace` | MACE-POLAR-1 (medium) | 2.3e-13 | 9.0e-13 | — | 6/6 (0.044) |
| `orb` | OrbMol-v2 | 1.1e-4 | 9.1e-4 | — | 6/6 (0.043) |

- UMA and eSEN were compared with `get_calculator(..., inference_settings="batch")`,
  the FP32 preset batch mode always uses; the ASE default (Nitro, TF32) is a
  different precision. The UMA batch models ran with the kit's MOLE split
  (27 layers each); the first run at `9671afd`, without it, gave the same
  agreement (`omat` + D3: 1.9e-5 eV/atom, 3.0e-3 eV/Å).
- OrbMol-v2's largest energy difference is OH⁻: 1.1e-4 eV/atom, i.e. 2.2e-4 eV
  on a total energy near -2060 eV, where one float32 spacing is 2.4e-4 eV. It
  was 9.6e-5 eV/atom before batch composition changed, and failed the plain
  1e-4 eV/atom gate once in between; hence the float32-spacing allowance,
  which leaves the gate at 1e-4 eV/atom for every slab and bulk cell.
- MACE-MH-1, Pt slab: the ASE `MACECalculator` stress differs from the
  finite-difference stress by 0.353 eV/Å³, and the batch stress agrees with the
  finite difference to 2.8e-6 eV/Å³, so the table's stress column for MACE
  covers the fully periodic cells (see
  [Known upstream quirks](../AGENTS.md#known-upstream-quirks)).
- MatterSim ran on the four periodic structures. The batch model refused the
  water molecule, and the ASE path computed it (-14.0813 eV with 1M + D3,
  -14.1175 eV with 5M).
- FlashTP (`enable_flash="auto"`, 7net-omni `matpes_pbe`) engaged in both ASE and
  batch mode; batch FlashTP against ASE plain e3nn: at most 9.1e-6 eV/atom and
  1.8e-3 eV/Å.
- torch's default dtype stayed float32 in every record except NequIP's, which
  left it at float64; NequIP therefore ran in a process of its own.

### Throughput

256 single points and 64 FIRE relaxations (`fmax=0.05`, at most 500 steps) of
37–38-atom `fcc111` (3×3×4) slabs of Pt, Pd, Cu, Ag, Au and Ni with O, OH, CO or
N at four sites, bottom two layers fixed, displaced by 0.03 Å. The ASE side
makes one call per structure and relaxes with ASE's FIRE; it was warmed on six
compositions first, so no recompilation fell inside its timed loops (checked
from the upstream log). The batch side used the helpers with
`autobatcher="auto"`; its first call includes choosing the batch size.

| Model | ASE, 256 single points | Batch, first call | Batch, repeat | Speed-up | ASE, 64 relaxations | Batch, 64 relaxations | Speed-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| SevenNet 7net-omni `matpes_pbe` + D3, FlashTP | 13.9 s | 2.27 s | 1.31 s | 10.5× | 225 s (69 steps on average) | 33.2 s | 6.8× |
| UMA uma-s-1p2p1 `omat` + D3 | 19.4 s | 4.73 s | 3.51 s | 5.5× | 388 s (84 steps) | 108 s | 3.6× |

- All 64 batch relaxations converged with both models. The first call finds
  the batch size while computing, so it is only 1.0–1.2 s slower than a
  repeat, and 6.1× (SevenNet) and 4.1× (UMA) faster than the ASE loop.
- The ASE loops ran 30–60 % slower than in the first run at `9671afd`
  (SevenNet 10.6 s and 169 s, UMA 12.8 s and 251 s), on another node; four
  bench runs since then gave 13.9–14.8 s and 225–258 s for SevenNet,
  18.3–20.7 s and 333–388 s for UMA, while the batch side varied by a few
  percent. Against the fastest ASE times the speed-ups are 8.1× and 5.1×
  (SevenNet), 3.6× and 2.3× (UMA). At `9671afd` the batch side itself took
  2.0 s / 28.9 s (SevenNet) and 9.5 s / 172 s (UMA), and UMA's first call
  187 s.
- UMA's ASE side ran on its default: Nitro refused the changing composition,
  and fairchem settled in its `general` TF32 mode. Batch mode runs the FP32
  `"batch"` preset, so the UMA row compares TF32 single structures with FP32
  batches.
- Before 0.7.0 chose the batch size itself, torch-sim's 500 000-atom memory
  probe (commit `336dbbd`) made UMA's first `batch_singlepoint` on five
  structures in three `pbc` groups take 1083 s.

### Batch size and UMA's MOLE layers

UMA `omat` on the same slabs, forward pass with forces and stress, time per
slab, at `adac0d7` (`mole` part; it ran as the pre-merge
`tsubame_profile_070_planner.py`, now part of the profile script):

| Slabs per batch | 1 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fairchem's MOLE (ms) | 67.5 | 17.9 | 19.4 | 24.0 | 34.8 | 35.5 | 36.7 |
| kit's MOLE split (ms) | 69.3 | 15.3 | 14.0 | 13.1 | 12.7 | 12.7 | 12.9 |
| peak memory (GiB) | 1.2 | 2.0 | 2.8 | 4.5 | 7.8 | 9.8 | 12.3 |

- Every MOLE call took the split (0 fallbacks), including the checkpointed
  blocks of 131 072 edges at 128 and 256 slabs. Peak memory is the same with
  either layer.
- On the GPU, split against upstream on the same state: at most 7.6e-5 eV in
  energy, 1.2e-3 eV/Å in forces and 1e-6 eV/Å³ in stress; upstream against
  a rerun of itself: 1.2e-4 eV, 9.2e-4 eV/Å and 2e-6 eV/Å³ (scatter-adds on
  the GPU are not deterministic).
- On the CPU at `5e2bbd0` (`mole_exact`, 8 slabs): with UMA's own blocks,
  split against upstream 1.5e-5 eV, 6.1e-5 eV/Å, 1.5e-7 eV/Å³, upstream
  against a rerun 1.5e-5 eV, 3.5e-5 eV/Å, 1.2e-7 eV/Å³; with 4096-edge
  blocks (195 calls through the block-offset path, 0 fallbacks) 1.5e-5 eV,
  1.4e-5 eV/Å, 1.1e-7 eV/Å³ against a rerun's 1.7e-5 eV, 3.1e-5 eV/Å,
  3.9e-7 eV/Å³. Upstream is not bit-reproducible even on the CPU, so this
  shows agreement at float32 round-off, not bit identity.
- Experiment only, not used: without activation checkpointing the split ran
  at 9.2 ms per slab at 64 slabs, but needed 24 GiB instead of 7.8 GiB, and
  128 slabs ran out of the slice's 46 GiB.
- The planner on 256 slabs at `239f6b4` (`planner` part; cap 70 % of 46 GiB
  free, 32 GiB): `batch_singlepoint` measured the size on the slabs
  themselves in pairs of 1 to 64. SevenNet + D3 went from 47 ms per slab
  alone to 5.7 ms at 32 (4.2 GiB); UMA from 58 ms to 12.8 ms at 64
  (7.3 GiB). Both ran out of input before the search stopped. The first call
  took 2.3 s and 3.9 s; repeat calls, which carry on from there, 4.2 and
  12.9 ms per slab, against 4.0 and 13.0 ms for all 256 in one batch. 64
  relaxations (29 s and 78 s) and 32 MD runs under the stored plan ran
  without error (torch-sim recomputes the metric in float32 there).

### Planner at `5114c02`

One `gpu_h` job (`planner` part, the same MIG slice type, 46 GiB free, so a
32 GiB cap). It ran after the fixes for short inputs and for memory taken
after a plan was made. Partitions list the structures per forward pass.

| 256 slabs unless noted | SevenNet + D3 | UMA |
|---|---|---|
| 1st call (finds the size) | 3.84 s, 1, 1, 2, 2, ..., 64, 64, 2 | 4.58 s, the same |
| 2nd call (carries on) | 4.20 ms/slab, 128 + 128 | 12.83 ms/slab, 128 + 128 |
| 3rd and 4th calls (settled) | 4.50 ms/slab, eight batches of 17-41 | 12.88 and 14.42 ms/slab, 62 + 62 + 63 + 64 + 5 |
| All 256 in one batch | 3.97 ms/slab (PyTorch peak 29.2 GiB) | 12.88 ms/slab (PyTorch peak 11.1 GiB) |
| 5 slabs, four calls | 1 + 1 + 3, then 5 in one batch | the same |
| 100 slabs, four calls | ..., 16, 16, 38; 32 + 32 + 36; 100; 100 | the same |
| 100 slabs settled / one batch | 4.15 / 4.14 ms/slab | 12.84 / 12.82 ms/slab |
| Memory held so that 70 % of the rest is below the chosen batch | 41.5 GiB held: batches of 10-23, peak 2.4 GiB under a 2.9 GiB cap, 5.05 ms/slab | 37.4 GiB held: 32 × 8, peak 3.4 GiB under a 5.1 GiB cap, 13.2 ms/slab |
| After releasing it | the settled batches again | the settled batches again |

- Short inputs settle on the second (5 slabs) or third call (100 slabs), with
  no measurement left; the fourth call on 100 slabs ran at the speed of one
  batch (the third one includes the warm-up run of the 100-slab remainder).
- With memory held, nothing ran out of memory. The relaxation/MD limit fell
  to the largest measured size that fits (SevenNet 16, UMA 32), and both came
  back after the release; relaxation and MD were checked through that limit
  only, not run under held memory. The free memory is read once, at the
  start of each call. A plan whose search ended at the cap while memory was
  held keeps that size after the memory returns (the test
  `test_carrying_on_checks_the_cap_before_the_next_size` stays at 16).
- **SevenNet settled 13 % slower than one batch**, in two parts. 4.50 to
  4.20 ms is the size choice: the plan took 32 because 32 and 128 measured
  within 2 % of each other (1.883 and 1.849 µs per metric unit), and the rule
  takes the smallest size within 2 % of the fastest; at `239f6b4` the gap was
  2.2 %, so it took 128. 4.20 to 3.97 ms is 128 + 128 against all 256, which
  the cap refused (twice the 16.7 GiB measured at 128 is over 32 GiB; the
  measured bytes include the device-wide drop, so they are not comparable
  with PyTorch's peak above). One possible reason for the flip is that the
  timed batches hold different slabs (largest metric first), so the time per
  metric unit may not be comparable between sizes; this is a hypothesis.
  Every whole-call timing here was as fast or faster for larger batches. The
  next commit takes the largest size within 2 % instead (user decision),
  which here is 128, about 4.2 ms per slab judging by the second call; that
  was not measured.
- UMA's two settled calls took 12.88 and 14.42 ms per slab, against 12.88 ms
  for one batch; why the second was slower is not known.
- The throughput table's "repeat" is the second call, which at 256 slabs
  still carries the search on; here SevenNet's settled calls were 7 % slower
  than its second call.
- The first calls took 3.8 s and 4.6 s, against 2.3 s and 3.9 s at
  `239f6b4`, with the same partition. The timed sizes from 4 up matched
  `239f6b4` within about 2 %; sizes 1 and 2 were slower (SevenNet at 1:
  47 against 16 µs per metric unit; UMA at 1 and 2: 2289 and 1562 against
  1529 and 796), and so was loading the models (14.5 s against 7.6 s, 12.5 s
  against 9.4 s). The extra time is start-up, not the search loop; whether
  the node or the code caused it is not separated. Small inputs vary more.
- 64 relaxations took 29.2 s and 77.7 s, all converged; MD stayed finite.

The first run at `336dbbd` also found MatterSim's NaN for a rattled water
molecule in batch mode and NequIP's process-wide float64 default dtype, which
broke a SevenNet ASE calculator and UMA Nitro built after it. Both are
described under [Known upstream quirks](../AGENTS.md#known-upstream-quirks).

## Reviewed 0.6.0 validation

Validated on 2026-09-22 after review of the release preparation. The source
hashes in the [machine-readable summary](validation-0.6.0.json) match the shipped
DFT source. Reproduce the CPU/GPU checks with
[tsubame_validation_060.py](../tests/gpu/tsubame_validation_060.py) on a scheduled
compute node. Earlier results remain in [validation history](validation-history.md).

### Review corrections

The review reproduced and fixed:

- Failure diagnostics were erased by an incorrect metadata-key check.
- Iteration checkpoints read stale/uninitialized mf.mo_* instead of callback
  orbitals; write failures were silently suppressed. Files now contain complete
  iteration data, and I/O failures propagate with their stage recorded.
- Restart lacked full physics/basis provenance and did not project across
  changed geometries. Density reuse compared current settings against themselves,
  so an electronic-state change could inherit the wrong old density.
- Forces followed by Hessian failed without retention. Hessian failures and
  nonfinite data now clear results and close the SCF log even with retention.
- DF auxiliary Hessian response was incorrectly Boolean; full response is
  integer 2. Unsupported options are rejected instead of being ignored.
- GPU Newton initialization needed native orthogonalization and device arrays;
  GPU solvent Fock APIs use dm_or_wfn instead of the CPU dm keyword.
- Molecular wrappers delegated to upstream info comparison that could miss or
  mishandle NumPy arrays. Effective snapshots now control the state cache.
- Reorganized documentation contained incorrect model names, MLIP config calls,
  spin conventions and a citation author. Correct prior material was moved to
  dedicated pages and new examples checked against the implemented API.

### Regression suite and real molecular models

- Lightweight environment: **360 passed, 10 skipped**, with 40 slow cases
  deselected. The skips are the explicitly optional real-PySCF tests.
- PySCF environment: **370 passed**, 40 slow cases deselected. This includes
  10 real CPU tests: failed-SCF diagnostics, atomic partial checkpoints,
  separate-process Newton restart, incompatible-physics rejection, projection,
  state changes, derivative cleanup and RHF Hessian/force finite differences.
- Ruff and documentation file/anchor checks passed.
- On Mac CPU, actual OrbMol and MACE-POLAR models were reused through
  OH doublet → OH-minus singlet → OH doublet. Each result matched a newly constructed
  calculator, including forces. OrbMol used orb-models 0.7.0, Python
  3.12.13, Torch 2.14.0; MACE used mace-torch 0.3.16, graph_longrange 0.4.0,
  Python 3.13.14 and Torch 2.13.0.
- OrbMol OH / OH-minus energies: **-2061.055002689 / -2062.792480946 eV**.
- MACE-POLAR OH energy changed from **-2061.068071241** to **-2061.086745760 eV**
  when a NumPy field was changed in place from zero to 0.05 V/Angstrom in z.
  The changed-field result matched a fresh calculation exactly in this test.

### TSUBAME4 CPU / H100 checks

The final sequential compute-node run on **r4n11** passed all **11 checks**.
Environment: ASE 3.28.0, PySCF 2.14.0, GPU4PySCF 1.8.1,
CuPy 13.4.1, pyscf-dispersion 1.5.0, CUDA module 12.8.0.
Tests run under a 15-minute iqrsh allocation, with two CPU threads.

Common settings: def2-SVP, density fitting with def2-universal-jkfit,
DFT grid level 3, NLC atom grid (50,194) without pruning,
SCF energy tolerance 1e-10 Hartree and orbital-gradient tolerance 1e-5.
Hessian settings: grid_response=false, auxbasis_response=2,
conv_tol_cpscf=1e-9. Exact case overrides are in the committed script.

| Case | CPU/GPU energy difference (eV) | Max force difference (eV/Angstrom) | Max Hessian difference (eV/Angstrom²) |
|---|---:|---:|---|
| `water_pbe` | 3.638e-11 | 8.079e-07 | 3.463e-04 |
| `oh_vv10` | 3.275e-06 | 1.451e-05 | CPU unsupported; GPU direct check passed |
| `water_d3zero` | 3.502e-11 | 8.079e-07 | 3.463e-04 |
| `water_d4` | 3.547e-11 | 8.079e-07 | 3.463e-04 |
| `water_cosmo` | 4.457e-11 | 3.406e-06 | 2.530e-04 |
| `water_newton_cosmo` | 1.605e-10 | 4.672e-05 | 2.341e-04 |
| `oh_newton_vv10` | 5.023e-07 | 3.020e-05 | CPU unsupported; GPU direct check passed |
| `water_smd` | 4.093e-11 | 6.784e-06 | 1.928e-04 |
| `rbh_ecp` | 1.364e-12 | 1.018e-08 | 1.066e-05 |

Every supported Hessian was also compared with a direct call on the **same
converged upstream SCF**, separately from cross-device comparisons. The maximum
same-SCF Hessian difference was **5.47e-10 eV/Angstrom²**, below 1e-7; force
comparisons used 1e-8 eV/Angstrom. Supported CPU/GPU Hessian differences were
below 3.47e-4 eV/Angstrom². The cross-device gates were 3e-5 eV for energy,
6e-4 eV/Angstrom for forces and 1e-2 eV/Angstrom² for Hessians.

Additional checks verified CPU→GPU checkpoint transfer, CPU/GPU Newton restart
from an explicitly permitted one-iteration checkpoint, and GPU open-shell
Newton density projection followed by charge-change rejection of the old guess.
Checkpoint write/read errors, source-file preservation and changed-geometry
restart are additionally covered by the local regression tests.

### Limits and numerical interpretation

- **CPU PySCF 2.14 UKS + NLC/VV10 Hessians are unsupported**, with or without
  DF. Tests require the explicit error; they do not call this CPU Hessian a
  successful calculation. Energy/forces and the GPU Hessian are verified.
- D3zero/D4 and SMD retain upstream finite-difference correction terms, with
  their step sizes recorded in metadata. There is no whole-system numerical
  Hessian implementation or implicit CPU fallback in the kit.
- Symmetry is not exact for every upstream Hessian. The symmetry gate is
  1e-3 eV/Angstrom²; no automatic symmetrization hides an upstream discrepancy.
- An additional water/PBE test with **grid_response=true** matched each
  upstream call, but CPU/GPU Hessians differed by **0.04062 eV/Angstrom²**.
  The upstream grid-response implementations differ; the primary comparison
  table uses false explicitly. Do not infer identical vibrational frequencies
  from matching energies or equal option names. Converge grids and SCF/response
  thresholds for the intended research calculation.
- An initially tighter OH/VV10 SCF test did not converge and correctly failed.
  The final benchmark uses the stated 1e-10 / 1e-5 thresholds; no kit default
  was relaxed to make that test pass.
- These tests establish API behavior and numerical agreement under the stated
  conditions, not convergence of Co/Ru research structures or absence of
  imaginary modes. Previous research OrbMol states affected by stale caching
  still require their own recalculation.
