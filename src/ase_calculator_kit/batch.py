"""Batched single points, relaxations and MD for many structures at once.

The model comes from :func:`ase_calculator_kit.get_batch_calculator`; these
helpers take and return plain ASE ``Atoms`` and run torch-sim underneath::

    from ase_calculator_kit import batch_relax, get_batch_calculator

    model = get_batch_calculator("sevennet", modal="matpes_pbe", dispersion=True)
    relaxed = batch_relax(atoms_list, model, fmax=0.05)
    energies = [atoms.get_potential_energy() for atoms in relaxed]

They exist because handing ``atoms_list`` straight to ``ts.optimize`` gets
three things silently wrong, all checked against torch-sim 0.6.2:

- ASE ``FixAtoms`` constraints are not carried over, so fixed slab layers move;
- the default convergence test is an energy change of 1e-3 eV, not ``fmax``;
- ``atoms.info`` is not read, so molecular models see no charge or spin.

Here the state is built by :func:`to_batch_state`, which carries ``FixAtoms``
(and refuses every other ASE constraint rather than dropping it), reads and
validates charge/multiplicity when the model needs them, and the relaxation
converges on the maximum force. torch-sim batches only structures with the
same ``pbc``, so mixed inputs (gas molecules next to slabs) are split into
groups and the results come back in input order.

Every returned ``Atoms`` is a copy of its input — ``info``, tags, constraints
and masses intact — with its results in a ``SinglePointCalculator``: energy,
forces, and stress when the structure has a periodic axis.
"""

from __future__ import annotations

from collections.abc import Sequence
import importlib
import inspect
import math
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.stress import full_3x3_to_voigt_6_stress

from .backends.mlip._molecular_state import _extract_molecular_state
from .errors import MissingDependencyError

__all__ = ["batch_md", "batch_relax", "batch_singlepoint", "to_batch_state"]


def _torch_sim():
    try:
        import torch
        import torch_sim as ts
    except ImportError as exc:
        raise MissingDependencyError("torch-sim-atomistic") from exc
    return torch, ts


def _as_list(atoms: Atoms | Sequence[Atoms]) -> list[Atoms]:
    atoms_list = [atoms] if isinstance(atoms, Atoms) else list(atoms)
    if not atoms_list:
        raise ValueError("No structures were given.")
    for index, item in enumerate(atoms_list):
        if not isinstance(item, Atoms):
            raise TypeError(f"Structure {index} is {type(item).__name__}, not ase.Atoms.")
        if len(item) == 0:
            raise ValueError(f"Structure {index} has no atoms.")
    return atoms_list


def _fixed_indices(atoms: Atoms, index: int) -> list[int]:
    """FixAtoms indices of one structure; any other constraint is an error."""
    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed.update(int(i) for i in constraint.get_indices())
            continue
        raise ValueError(
            f"Structure {index} carries an ASE {type(constraint).__name__} "
            "constraint. Batch mode carries only FixAtoms into torch-sim, and "
            "torch-sim would drop anything else without a word. Remove it, or "
            "run this structure through get_calculator() and an ASE optimizer."
        )
    return sorted(fixed)


def _check_nonperiodic(atoms: Atoms, index: int, model) -> None:
    message = getattr(model, "nonperiodic_error", None)
    if message and not atoms.pbc.any():
        raise ValueError(f"Structure {index}: {message}")


def _check_inputs(atoms_list: list[Atoms], model) -> None:
    """Every refusal of :func:`to_batch_state`, before any group is computed.

    The helpers compute one pbc group after another, so without this a bad
    structure in a later group would surface only after the earlier groups
    had used the GPU, and their results would be lost with the exception.
    """
    needs_state = bool(getattr(model, "requires_charge_spin", False))
    for index, item in enumerate(atoms_list):
        _fixed_indices(item, index)
        _check_nonperiodic(item, index, model)
        if needs_state:
            try:
                _extract_molecular_state(item)
            except ValueError as exc:
                raise ValueError(f"Structure {index}: {exc}") from exc


def _group_by_pbc(atoms_list: list[Atoms]) -> list[list[int]]:
    groups: dict[tuple[bool, ...], list[int]] = {}
    for index, atoms in enumerate(atoms_list):
        groups.setdefault(tuple(bool(p) for p in atoms.pbc), []).append(index)
    return list(groups.values())


def _resolve_autobatcher(autobatcher: Any, model) -> Any:
    if isinstance(autobatcher, str):
        if autobatcher != "auto":
            raise ValueError(
                "autobatcher must be 'auto', a bool or a torch-sim autobatcher, "
                f"got {autobatcher!r}."
            )
        return model.device.type == "cuda"
    return autobatcher


#: Upper bound on the GPU memory a batch may use, as a fraction of the memory
#: free when the batch size is measured (user decision for 0.7.0: 70 %).
MEMORY_FRACTION = 0.7
#: Keep doubling the batch while the time per structure drops by more than 3 %.
_GAIN = 0.97
#: Of the sizes measured, take the smallest within 2 % of the fastest.
_TIE = 1.02
#: Reuse a measurement for inputs whose largest structure is within 25 %.
_BAND = 1.25
_OOM_MESSAGES = ("CUDA out of memory", "Failed to allocate")


def _check_fraction(max_memory_fraction: float) -> float:
    fraction = float(max_memory_fraction)
    if not 0.0 < fraction <= 0.95:
        raise ValueError(f"max_memory_fraction must be in (0, 0.95], got {max_memory_fraction!r}.")
    return fraction


def _memory_metrics(atoms_list: list[Atoms], model) -> np.ndarray:
    """torch-sim's ``memory_scales_with`` metric per structure, on the CPU.

    torch-sim computes ``n_atoms_x_density`` one structure at a time on the
    model's device for anything not fully periodic, and its batchers do so
    again on every call; this is the same formula from the ASE objects.
    """
    scales = getattr(model, "memory_scales_with", "n_atoms_x_density")
    n_atoms = np.array([len(item) for item in atoms_list], dtype=float)
    if scales == "n_atoms":
        return n_atoms
    if scales == "n_atoms_x_density":
        out = np.empty(len(atoms_list))
        for index, item in enumerate(atoms_list):
            n = n_atoms[index]
            if item.pbc.all():
                volume = abs(item.cell.volume) / 1000.0  # nm^3, as torch-sim
                out[index] = n * n / volume if volume > 0 else n
            else:
                extent = item.positions.max(axis=0) - item.positions.min(axis=0)
                extent = extent + np.where(item.pbc, 0.0, 2.0)
                out[index] = n * n / (np.prod(extent) / 1000.0)
        return out
    _, ts = _torch_sim()  # "n_edges" and anything newer: torch-sim's own code
    state = ts.io.atoms_to_state(atoms_list, "cpu", model.dtype)
    return np.asarray(ts.autobatching.calculate_memory_scalers(state, scales), dtype=float)


def _free_memory(device) -> float:
    """Bytes free on ``device`` (CUDA), or infinity elsewhere."""
    import torch

    if getattr(device, "type", str(device)) != "cuda":
        return float("inf")
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return float(torch.cuda.mem_get_info(device)[0])


def _measure(model, state) -> tuple[float, float]:
    """Seconds of one forward pass after a warm-up one, and the bytes it held.

    The warm-up absorbs allocation, kernel selection and recompilation for a
    new shape (OrbMol compiles per size). Memory is the larger of PyTorch's
    peak and what the device lost overall, which also sees allocators outside
    PyTorch (Warp's neighbour lists).
    """
    import time

    import torch

    cuda = model.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.empty_cache()  # so that the previous size's cache is not counted as free
        free_before = torch.cuda.mem_get_info(model.device)[0]
        base = torch.cuda.memory_allocated(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    model(state)
    if cuda:
        torch.cuda.synchronize(model.device)
    best = float("inf")
    for _ in range(2):
        start = time.perf_counter()
        model(state)
        if cuda:
            torch.cuda.synchronize(model.device)
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        if elapsed > 0.2:  # long enough that one run is not noise
            break
    if not cuda:
        return best, 0.0
    peak = torch.cuda.max_memory_allocated(model.device) - base
    lost = free_before - torch.cuda.mem_get_info(model.device)[0]
    return best, float(max(peak, lost))


def _is_oom(exc: BaseException) -> bool:
    return any(message in str(exc) for message in _OOM_MESSAGES)


def _plan_batch(model, members: list[Atoms], metrics: np.ndarray, fraction: float) -> float:
    """Largest total memory metric per batch, chosen for speed under a memory cap.

    The largest structure of the group is run as 1, 2, 4, ... copies, each
    timed, until the time per structure stops dropping (by more than 3 %),
    the next size would pass ``fraction`` of the free GPU memory, or the
    batch covers the whole input. The smallest size within 2 % of the
    fastest wins: a full GPU is not the goal (upstream UMA got twice as slow
    per structure when it was filled). Every measured size has run, so the
    chosen one is known to fit.

    The result is cached on the model per pbc and fraction, and reused for
    inputs whose largest structure is within 25 % of the measured one, when
    the measurement was complete or the new input is within 25 % of the
    largest batch it ran. Such an input is kept in one batch only if the
    memory measured for that batch, scaled to the input, stays under the
    cap; otherwise it is split at the measured size.
    """
    torch, _ = _torch_sim()
    rep_index = int(np.argmax(metrics))
    rep_metric = float(metrics[rep_index])
    total = float(metrics.sum())
    key = (tuple(bool(p) for p in members[rep_index].pbc), fraction)
    cache = getattr(model, "_kit_batch_plans", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            model._kit_batch_plans = cache
        except (AttributeError, TypeError):  # a model that refuses new attributes
            pass
    known = cache.get(key)
    if known is not None:
        same_kind = known["rep_metric"] / _BAND <= rep_metric <= known["rep_metric"] * _BAND
        if same_kind and (known["complete"] or total <= known["covered"] * _BAND):
            # The metric tracks memory, so the measured total carries over;
            # one structure always fits, as it did in the measurement. When
            # the whole input in one batch was the fastest size measured, a
            # slightly larger input (relaxed slabs are denser) stays whole if
            # the measured memory, scaled up to it, is still under the cap.
            limit = known["limit"]
            if (
                not known["complete"]
                and limit >= known["covered"]
                and known["used_at_covered"] * total / known["covered"] <= known["budget"]
            ):
                limit = max(limit, total * (1 + 1e-4))
            return max(limit, rep_metric * (1 + 1e-4))

    rep = members[rep_index]
    budget = fraction * _free_memory(model.device)
    measured: list[tuple[int, float, float]] = []  # (copies, seconds per structure, bytes)
    stop = "input"
    copies = 1
    try:
        while True:
            state = to_batch_state([rep] * copies, model)
            try:
                seconds, used = _measure(model, state)
            except (RuntimeError, MemoryError) as exc:
                if not _is_oom(exc):
                    raise
                stop = "out of memory"
                break
            finally:
                del state
            if used > budget:
                stop = "over the memory cap"
                break
            measured.append((copies, seconds / copies, used))
            if copies * rep_metric >= total:
                break  # this batch already holds the whole input
            if len(measured) >= 2 and measured[-1][1] > _GAIN * measured[-2][1]:
                stop = "no faster"
                break
            if 2 * used > budget:
                stop = "next size over the memory cap"
                break
            # Double, but end exactly at the input's size rather than past it.
            copies = min(2 * copies, max(copies + 1, math.ceil(total / rep_metric - 1e-9)))
    finally:
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
            torch.cuda.empty_cache()
    if measured:
        fastest = min(per for _, per, _ in measured)
        best = min(n for n, per, _ in measured if per <= _TIE * fastest)
    else:  # not even one copy fitted the budget: one structure at a time
        best = 1
    # torch-sim recomputes the metric in the model's dtype; the margin keeps a
    # float32 rounding of the largest structure from exceeding the limit.
    limit = best * rep_metric * (1 + 1e-4)
    largest, _, used_at_largest = measured[-1] if measured else (1, 0.0, 0.0)
    cache[key] = {
        "limit": limit, "rep_metric": rep_metric, "complete": stop != "input",
        "stop": stop, "budget": budget, "covered": largest * rep_metric,
        "used_at_covered": used_at_largest, "measured": measured,
    }
    return limit


def _bins(metrics: np.ndarray, limit: float | None) -> list[list[int]]:
    """First-fit decreasing: indices into ``metrics``, each bin within ``limit``."""
    order = np.argsort(-metrics, kind="stable")
    if limit is None:
        return [sorted(order.tolist())]
    bins: list[list[int]] = []
    room: list[float] = []
    for index in order.tolist():
        size = float(metrics[index])
        for k, free in enumerate(room):
            if size <= free:
                bins[k].append(index)
                room[k] = free - size
                break
        else:
            bins.append([index])
            room.append(limit - size)
    return [sorted(b) for b in bins]


def _batch_limit(model, members: list[Atoms], autobatcher: Any, fraction: float):
    """``None`` for one batch, a torch-sim batcher passed in, or a metric limit."""
    batching = _resolve_autobatcher(autobatcher, model)
    if batching is False:
        return None, None
    metrics = _memory_metrics(members, model)
    if batching is True:
        if len(members) == 1:
            return None, metrics
        return _plan_batch(model, members, metrics, fraction), metrics
    return batching, metrics  # a torch-sim autobatcher, used as it is


def _torchsim_batcher(ts, model, limit, *, in_flight: bool):
    """What ``ts.optimize`` / ``ts.integrate`` get for a limit from :func:`_batch_limit`."""
    if limit is None:
        return False
    if not isinstance(limit, float):
        return limit
    cls = ts.InFlightAutoBatcher if in_flight else ts.BinningAutoBatcher
    return cls(model=model, memory_scales_with=model.memory_scales_with, max_memory_scaler=limit)


def to_batch_state(atoms: Atoms | Sequence[Atoms], model):
    """Build a torch-sim ``SimState`` the way the batch helpers do.

    Use it to drive ``ts.static`` / ``ts.optimize`` / ``ts.integrate``
    directly without losing what plain ``ts.initialize_state`` drops:

    - ``FixAtoms`` becomes torch-sim's ``FixAtoms`` (other ASE constraints
      raise ``ValueError``);
    - for models that need it, ``atoms.info["charge"]`` and
      ``atoms.info["spin"]`` (multiplicity) are validated per structure and
      stored on the state, together with any other per-structure inputs the
      model declares (MACE-POLAR's ``external_field``).

    All structures must share ``pbc``; the ``batch_*`` helpers group them
    for you.
    """
    torch, ts = _torch_sim()
    atoms_list = _as_list(atoms)
    pbc = atoms_list[0].pbc
    if any(not np.array_equal(item.pbc, pbc) for item in atoms_list[1:]):
        raise ValueError(
            "All structures in one torch-sim state must share pbc. "
            "batch_singlepoint / batch_relax / batch_md group them automatically."
        )
    extras = dict(getattr(model, "extras", None) or {})
    needs_state = bool(getattr(model, "requires_charge_spin", False))
    padding = getattr(model, "molecule_cell_padding", None)

    prepared: list[Atoms] = []
    fixed: list[int] = []
    offset = 0
    for index, item in enumerate(atoms_list):
        fixed.extend(offset + i for i in _fixed_indices(item, index))
        _check_nonperiodic(item, index, model)
        copy = item.copy()
        copy.set_constraint()
        copy.calc = None
        if padding is not None and not copy.pbc.any() and abs(copy.cell.volume) < 1e-8:
            extent = copy.positions.max(axis=0) - copy.positions.min(axis=0)
            copy.set_cell(np.diag(extent + padding), scale_atoms=False)
        if needs_state:
            try:
                electronic = _extract_molecular_state(item)
            except ValueError as exc:
                raise ValueError(f"Structure {index}: {exc}") from exc
            copy.info["charge"] = electronic["charge"]
            copy.info["spin"] = electronic["spin"]
            for ts_key, info_key in extras.items():
                if info_key == "external_field":
                    copy.info[info_key] = electronic["external_field"].tolist()
        prepared.append(copy)
        offset += len(item)

    state = ts.io.atoms_to_state(
        prepared, model.device, model.dtype, system_extras_map=extras or None
    )
    if fixed:
        state.constraints = [
            ts.constraints.FixAtoms(
                atom_idx=torch.tensor(fixed, dtype=torch.long, device=state.device)
            )
        ]
    return state


def _split(values, counts: list[int]) -> list[np.ndarray]:
    """Per-structure blocks of an atom-indexed tensor (structures are contiguous)."""
    return np.split(values.detach().cpu().numpy(), np.cumsum(counts)[:-1])


def _finish(
    source: Atoms,
    *,
    energy: float,
    forces: np.ndarray | None,
    stress: np.ndarray | None,
    positions: np.ndarray | None = None,
    cell: np.ndarray | None = None,
    momenta: np.ndarray | None = None,
) -> Atoms:
    out = source.copy()
    if cell is not None:
        out.set_cell(cell, scale_atoms=False)
    if positions is not None:
        out.set_positions(positions, apply_constraint=False)
    if momenta is not None:
        out.set_momenta(momenta, apply_constraint=False)
    results: dict[str, Any] = {"energy": energy, "free_energy": energy}
    # NaN values are kept, not dropped (invariant 15): a missing property
    # reads as "not computed", a NaN as what it is, a failed evaluation.
    if forces is not None:
        results["forces"] = forces
    # Stress needs a volume. Without a periodic axis or with a degenerate
    # cell (a slab whose vacuum axis has length zero) there is none, and the
    # model's number is an artefact of the normalisation, not a stress.
    if stress is not None and out.pbc.any() and abs(out.cell.volume) > 1e-8:
        results["stress"] = full_3x3_to_voigt_6_stress(stress)
    out.calc = SinglePointCalculator(out, **results)
    return out


def batch_singlepoint(
    atoms: Atoms | Sequence[Atoms],
    model,
    *,
    autobatcher: Any = "auto",
    max_memory_fraction: float = MEMORY_FRACTION,
) -> list[Atoms]:
    """Energies, forces and stresses of many structures in batches.

    Parameters
    ----------
    atoms:
        One ``Atoms`` or a sequence of them; sizes and compositions may differ.
    model:
        From :func:`get_batch_calculator`.
    autobatcher:
        ``"auto"`` (default) chooses the batch size on CUDA and puts everything
        in one batch on the CPU. ``True`` chooses it on any device, ``False``
        runs one batch, and a torch-sim ``BinningAutoBatcher`` is used as it
        is. The choice times the largest structure in batches of 1, 2, 4, ...
        copies and takes the fastest size, never more than
        ``max_memory_fraction`` of the GPU memory free at that moment. It is
        kept on the model, so later calls with the same pbc on structures
        within 25 % of the measured size start at once.
    max_memory_fraction:
        Upper bound on the GPU memory one batch may use, as a fraction of the
        free memory when the batch size is chosen (0.7 by default, at most
        0.95).

    Returns
    -------
    list of Atoms
        Copies of the inputs, in input order, each with a
        ``SinglePointCalculator`` holding the results.
    """
    torch, ts = _torch_sim()
    atoms_list = _as_list(atoms)
    fraction = _check_fraction(max_memory_fraction)
    _check_inputs(atoms_list, model)
    out: list[Atoms | None] = [None] * len(atoms_list)
    for group in _group_by_pbc(atoms_list):
        members = [atoms_list[i] for i in group]
        limit, metrics = _batch_limit(model, members, autobatcher, fraction)
        if limit is not None and not isinstance(limit, float):
            _static_with_batcher(ts, model, members, group, limit, atoms_list, out)
            continue
        bins = [list(range(len(members)))] if metrics is None else _bins(metrics, limit)
        for chunk in bins:
            # The model is called directly: ts.static recomputes the memory
            # metric on the device and repacks the batch, which cost as much
            # as the SevenNet forward pass itself for 256 slabs.
            state = to_batch_state([members[k] for k in chunk], model)
            results = model(state)
            counts = state.n_atoms_per_system.tolist()
            energies = results["energy"].detach().reshape(-1).cpu().numpy()
            forces = results.get("forces") if model.compute_forces else None
            forces = None if forces is None else _split(forces, counts)
            stress = results.get("stress") if model.compute_stress else None
            stress = None if stress is None else stress.detach().cpu().numpy().reshape(-1, 3, 3)
            for j, k in enumerate(chunk):
                index = group[k]
                out[index] = _finish(
                    atoms_list[index],
                    energy=float(energies[j]),
                    forces=None if forces is None else forces[j],
                    stress=None if stress is None else stress[j],
                )
            del state, results
    return out  # type: ignore[return-value]


def _static_with_batcher(ts, model, members, group, batcher, atoms_list, out) -> None:
    """``ts.static`` with a torch-sim batcher the caller built themselves."""
    props = ts.static(to_batch_state(members, model), model, autobatcher=batcher)
    for k, index in enumerate(group):
        prop = props[k]
        forces = prop.get("forces") if model.compute_forces else None
        stress = prop.get("stress") if model.compute_stress else None
        out[index] = _finish(
            atoms_list[index],
            energy=float(prop["potential_energy"].reshape(-1)[0]),
            forces=None if forces is None else forces.detach().cpu().numpy().reshape(-1, 3),
            stress=None if stress is None else stress.detach().cpu().numpy().reshape(3, 3),
        )


def _keyword_names(fn) -> tuple[set[str], bool]:
    params = inspect.signature(fn).parameters.values()
    names = {
        p.name for p in params
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and p.name not in ("state", "model", "cell_filter")
    }
    return names, any(p.kind is p.VAR_KEYWORD for p in params)


def _split_optimizer_kwargs(ts, method, kwargs: dict[str, Any]) -> tuple[dict, dict]:
    """Send each optimizer keyword to the torch-sim function that takes it.

    ``ts.optimize`` hands ``**optimizer_kwargs`` to the step function only, so
    a setting the init function reads (FIRE's ``dt_start``, BFGS's
    ``max_step``/``alpha``, L-BFGS's ``step_size``) would raise. A name both
    take (FIRE's ``fire_flavor``, ``alpha_start``) goes to both, which keeps
    them consistent. Unknown names raise with the accepted ones listed.
    """
    if not kwargs:
        return {}, {}
    registry = importlib.import_module("torch_sim.optimizers").OPTIM_REGISTRY
    init_fn, step_fn = registry[method]
    init_names, _ = _keyword_names(init_fn)
    step_names, step_takes_any = _keyword_names(step_fn)
    unknown = sorted(set(kwargs) - init_names - step_names)
    if unknown and not step_takes_any:
        raise TypeError(
            f"optimizer={method.value!r} has no setting {', '.join(map(repr, unknown))}; "
            f"it accepts {', '.join(sorted(init_names | step_names))}."
        )
    init = {k: v for k, v in kwargs.items() if k in init_names}
    step = {
        k: v for k, v in kwargs.items()
        if k in step_names or (step_takes_any and k not in init_names)
    }
    return init, step


def batch_relax(
    atoms: Atoms | Sequence[Atoms],
    model,
    *,
    fmax: float = 0.05,
    max_steps: int = 1000,
    optimizer: str = "fire",
    relax_cell: bool = False,
    cell_filter: str = "frechet",
    autobatcher: Any = "auto",
    max_memory_fraction: float = MEMORY_FRACTION,
    steps_between_swaps: int = 5,
    **optimizer_kwargs: Any,
) -> list[Atoms]:
    """Relax many structures at once until every force is below ``fmax``.

    Parameters
    ----------
    fmax:
        Convergence threshold on the largest atomic force, eV/Angstrom, as in
        ASE optimizers. Forces on ``FixAtoms`` atoms are excluded. With
        ``relax_cell=True`` the cell forces must converge too.
    max_steps:
        Upper bound on optimizer steps per structure.
    optimizer:
        A torch-sim optimizer name: ``"fire"`` (default; ASE's FIRE flavour),
        ``"lbfgs"``, ``"bfgs"`` or ``"gradient_descent"``.
    relax_cell:
        Also relax the cell (fully periodic structures only), through
        torch-sim's ``cell_filter`` — ``"frechet"`` (default, ASE's
        ``FrechetCellFilter``) or ``"unit"``.
    autobatcher:
        As in :func:`batch_singlepoint` (a torch-sim ``InFlightAutoBatcher``
        is accepted here); converged structures leave the batch and waiting
        ones take their place, so the GPU stays full until the last ones.
    max_memory_fraction:
        As in :func:`batch_singlepoint`.
    steps_between_swaps:
        How often convergence is checked and the batch refilled.
    **optimizer_kwargs:
        Settings of the torch-sim optimizer, sent by name to its init and/or
        step function, e.g. ``max_step=0.1`` (Angstrom; all three methods),
        ``dt_start``/``dt_max`` (FIRE), ``max_history`` (L-BFGS) or ``alpha``
        (BFGS initial Hessian). An unknown name raises ``TypeError`` listing
        the accepted ones.

    Returns
    -------
    list of Atoms
        Relaxed copies in input order, with energy, forces and (periodic)
        stress at the final geometry, and ``info["converged"]`` telling
        whether the structure met ``fmax`` within ``max_steps``.
    """
    torch, ts = _torch_sim()
    atoms_list = _as_list(atoms)
    fraction = _check_fraction(max_memory_fraction)
    _check_inputs(atoms_list, model)
    if relax_cell and not all(item.pbc.all() for item in atoms_list):
        raise ValueError("relax_cell=True needs fully periodic structures (pbc on all three axes).")
    method = ts.Optimizer(optimizer)
    convergence = ts.generate_force_convergence_fn(
        force_tol=fmax, include_cell_forces=relax_cell
    )
    init_kwargs, step_kwargs = _split_optimizer_kwargs(ts, method, optimizer_kwargs)
    if relax_cell:
        init_kwargs["cell_filter"] = ts.CellFilter(cell_filter)

    out: list[Atoms | None] = [None] * len(atoms_list)
    for group in _group_by_pbc(atoms_list):
        members = [atoms_list[i] for i in group]
        limit, _ = _batch_limit(model, members, autobatcher, fraction)
        state = to_batch_state(members, model)
        final = ts.optimize(
            state,
            model,
            optimizer=method,
            convergence_fn=convergence,
            max_steps=max_steps,
            steps_between_swaps=steps_between_swaps,
            autobatcher=_torchsim_batcher(ts, model, limit, in_flight=True),
            init_kwargs=init_kwargs or None,
            **step_kwargs,
        )
        converged = convergence(final, None).detach().cpu().numpy()
        counts = final.n_atoms_per_system.tolist()
        positions = _split(final.positions, counts)
        forces = _split(final.forces, counts)
        cells = final.row_vector_cell.detach().cpu().numpy()
        energies = final.energy.detach().cpu().numpy().reshape(-1)
        stress = getattr(final, "stress", None)
        stresses = None if stress is None else stress.detach().cpu().numpy()
        for k, index in enumerate(group):
            done = _finish(
                atoms_list[index],
                energy=float(energies[k]),
                forces=forces[k],
                stress=None if stresses is None else stresses[k],
                positions=positions[k],
                cell=cells[k] if relax_cell else None,
            )
            done.info["converged"] = bool(converged[k])
            out[index] = done
    return out  # type: ignore[return-value]


def batch_md(
    atoms: Atoms | Sequence[Atoms],
    model,
    *,
    temperature_K: float,
    steps: int,
    timestep_fs: float = 1.0,
    ensemble: str = "nvt_langevin",
    seed: int | None = None,
    autobatcher: Any = "auto",
    max_memory_fraction: float = MEMORY_FRACTION,
    trajectory_reporter: Any = None,
    **integrator_kwargs: Any,
) -> list[Atoms]:
    """Run the same MD protocol on many structures at once.

    Parameters
    ----------
    temperature_K:
        Target temperature in kelvin; initial velocities are drawn from a
        Maxwell-Boltzmann distribution at this temperature (momenta already
        on the input atoms are not used).
    steps:
        Number of MD steps.
    timestep_fs:
        Time step in femtoseconds.
    ensemble:
        A torch-sim integrator name: ``"nvt_langevin"`` (default), ``"nve"``,
        ``"nvt_nose_hoover"``, ``"nvt_vrescale"``, ``"npt_langevin_isotropic"``,
        ... Thermostat/barostat settings go in ``**integrator_kwargs`` in
        torch-sim's units.
    seed:
        Seed for the initial velocities and the Langevin noise.
    autobatcher, max_memory_fraction:
        As in :func:`batch_singlepoint`; every structure runs the same number
        of steps, so batches are packed once and run one after another.
    trajectory_reporter:
        Passed to ``ts.integrate``, e.g.
        ``{"filenames": ["md_0.h5", ...], "state_frequency": 100}``; only for
        inputs that share one ``pbc``, so that filenames follow input order.

    Returns
    -------
    list of Atoms
        Final frames in input order, with momenta, and energy and forces of
        the final positions.
    """
    torch, ts = _torch_sim()
    atoms_list = _as_list(atoms)
    fraction = _check_fraction(max_memory_fraction)
    _check_inputs(atoms_list, model)
    groups = _group_by_pbc(atoms_list)
    if trajectory_reporter is not None and len(groups) > 1:
        raise ValueError(
            "trajectory_reporter needs structures that share one pbc; run "
            "batch_md once per pbc group."
        )
    integrator = ts.Integrator(ensemble)

    out: list[Atoms | None] = [None] * len(atoms_list)
    for group in groups:
        members = [atoms_list[i] for i in group]
        limit, _ = _batch_limit(model, members, autobatcher, fraction)
        state = to_batch_state(members, model)
        if seed is not None:
            state.rng = seed
        final = ts.integrate(
            state,
            model,
            integrator=integrator,
            n_steps=steps,
            temperature=temperature_K,
            timestep=timestep_fs * 1e-3,  # torch-sim takes picoseconds
            autobatcher=_torchsim_batcher(ts, model, limit, in_flight=False),
            trajectory_reporter=trajectory_reporter,
            **integrator_kwargs,
        )
        counts = final.n_atoms_per_system.tolist()
        positions = _split(final.positions, counts)
        momenta = _split(final.momenta, counts)
        forces = _split(final.forces, counts)
        cells = final.row_vector_cell.detach().cpu().numpy()
        energies = final.energy.detach().cpu().numpy().reshape(-1)
        moves_cell = ensemble.startswith("npt")
        for k, index in enumerate(group):
            out[index] = _finish(
                atoms_list[index],
                energy=float(energies[k]),
                forces=forces[k],
                stress=None,
                positions=positions[k],
                cell=cells[k] if moves_cell else None,
                momenta=momenta[k],
            )
    return out  # type: ignore[return-value]
