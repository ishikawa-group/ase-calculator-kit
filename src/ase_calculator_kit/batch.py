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


def _autobatcher(ts, model, state, autobatcher: Any, *, in_flight: bool) -> Any:
    """Turn ``autobatcher=True`` into a torch-sim batcher with a known memory limit.

    torch-sim sizes batches by running the model on ever larger copies of the
    smallest and largest structure until the GPU runs out of memory or 500 000
    atoms are reached. That takes minutes for a large model, and
    ``ts.optimize`` alone does it two or three times per call. Here it is done
    once, with ``BinningAutoBatcher``, and stops at four times the atoms of the
    input (at least 1000): room for far more than the input holds buys
    nothing. The limit is kept on the model per pbc, then reused while later
    inputs stay within 25 % of the measured size range (torch-sim's
    ``memory_scales_with`` metric) and either fit under it in one batch or
    would not widen the probe. Other inputs are measured again. A torch-sim
    autobatcher passed in is used as it is.
    """
    batching = _resolve_autobatcher(autobatcher, model)
    if batching is not True:
        return batching
    cls = ts.InFlightAutoBatcher if in_flight else ts.BinningAutoBatcher
    return cls(
        model=model,
        memory_scales_with=model.memory_scales_with,
        max_memory_scaler=_memory_limit(ts, model, state),
    )


_MEMORY_BAND = 1.25
#: The probe stops at this many times the atoms of the input group (but at
#: least _PROBE_MIN_ATOMS, at most torch-sim's own 500 000): measuring room
#: for far more than the input holds is what made a first call on five UMA
#: structures take 18 minutes on an H100 MIG slice.
_PROBE_HEADROOM = 4
_PROBE_MIN_ATOMS = 1_000
_PROBE_MAX_ATOMS = 500_000


def _memory_limit(ts, model, state) -> float:
    metrics = ts.autobatching.calculate_memory_scalers(state, model.memory_scales_with)
    low, high, total = min(metrics), max(metrics), sum(metrics)
    wanted = min(max(_PROBE_HEADROOM * state.n_atoms, _PROBE_MIN_ATOMS), _PROBE_MAX_ATOMS)
    key = tuple(bool(p) for p in np.atleast_1d(state.pbc.detach().cpu().numpy()))
    cache = getattr(model, "_kit_memory_limits", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            model._kit_memory_limits = cache
        except (AttributeError, TypeError):  # a model that refuses new attributes
            pass
    known = cache.get(key)
    if known is not None:
        limit, measured_low, measured_high, probed_atoms = known
        # The metric of a slab or molecule follows its bounding box, so a
        # relaxed or freshly generated structure never lands exactly inside
        # the measured range. Within this band it is the same kind of input;
        # the band is relative to the measured range, so it cannot drift.
        same_kind = (
            measured_low / _MEMORY_BAND <= low
            and high <= measured_high * _MEMORY_BAND
            and high <= limit
        )
        # A probe that reached its atom cap without running out of memory
        # returns a floor, not the capacity: reuse it when this input fits
        # under it in one batch, or when a wider probe would not be wider.
        if same_kind and (total <= limit or wanted <= probed_atoms):
            return limit
    probe = ts.BinningAutoBatcher(
        model=model,
        memory_scales_with=model.memory_scales_with,
        max_atoms_to_try=wanted,
        max_memory_padding=0.9,  # what torch-sim's own runners use
        # torch-sim 0.6.0 (the version orb-models allows) recognises only the
        # first message; Warp's neighbour lists report "Failed to allocate".
        oom_error_message=["CUDA out of memory", "Failed to allocate"],
    )
    try:
        limit = float(probe.load_states(state))
    finally:
        # Hand the memory the probe left cached back to the device, so Warp's
        # separate allocator is not starved on the next call (torch-sim 0.6.2
        # does this itself; 0.6.0 does not).
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    cache[key] = (limit, low, high, wanted)
    return limit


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


def _split(values, system_idx, n_systems: int) -> list[np.ndarray]:
    values = values.detach().cpu().numpy()
    owner = system_idx.detach().cpu().numpy()
    return [values[owner == k] for k in range(n_systems)]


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
) -> list[Atoms]:
    """Energies, forces and stresses of many structures in batches.

    Parameters
    ----------
    atoms:
        One ``Atoms`` or a sequence of them; sizes and compositions may differ.
    model:
        From :func:`get_batch_calculator`.
    autobatcher:
        ``"auto"`` (default) sizes batches to GPU memory on CUDA and puts
        everything in one batch on the CPU; ``True``/``False`` or a torch-sim
        ``BinningAutoBatcher`` are accepted too. The GPU memory limit is
        measured up to four times the input's atoms and kept on the model, so
        later calls with the same pbc on structures within 25 % of the
        measured size skip the measurement, unless they hold more atoms than
        it covered.

    Returns
    -------
    list of Atoms
        Copies of the inputs, in input order, each with a
        ``SinglePointCalculator`` holding the results.
    """
    torch, ts = _torch_sim()
    atoms_list = _as_list(atoms)
    _check_inputs(atoms_list, model)
    out: list[Atoms | None] = [None] * len(atoms_list)
    for group in _group_by_pbc(atoms_list):
        members = [atoms_list[i] for i in group]
        state = to_batch_state(members, model)
        batching = _autobatcher(ts, model, state, autobatcher, in_flight=False)
        props = ts.static(state, model, autobatcher=batching)
        for k, index in enumerate(group):
            prop = props[k]
            energy = float(prop["potential_energy"].reshape(-1)[0])
            forces = prop.get("forces")
            stress = prop.get("stress")
            out[index] = _finish(
                atoms_list[index],
                energy=energy,
                forces=None if forces is None else forces.detach().cpu().numpy().reshape(-1, 3),
                stress=None if stress is None else stress.detach().cpu().numpy().reshape(3, 3),
            )
    return out  # type: ignore[return-value]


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
        As in :func:`batch_singlepoint`; converged structures leave the batch
        and waiting ones take their place.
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
        state = to_batch_state(members, model)
        batching = _autobatcher(ts, model, state, autobatcher, in_flight=True)
        final = ts.optimize(
            state,
            model,
            optimizer=method,
            convergence_fn=convergence,
            max_steps=max_steps,
            steps_between_swaps=steps_between_swaps,
            autobatcher=batching,
            init_kwargs=init_kwargs or None,
            **step_kwargs,
        )
        converged = convergence(final, None).detach().cpu().numpy()
        n = final.n_systems
        positions = _split(final.positions, final.system_idx, n)
        forces = _split(final.forces, final.system_idx, n)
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
        state = to_batch_state(members, model)
        if seed is not None:
            state.rng = seed
        batching = _autobatcher(ts, model, state, autobatcher, in_flight=False)
        final = ts.integrate(
            state,
            model,
            integrator=integrator,
            n_steps=steps,
            temperature=temperature_K,
            timestep=timestep_fs * 1e-3,  # torch-sim takes picoseconds
            autobatcher=batching,
            trajectory_reporter=trajectory_reporter,
            **integrator_kwargs,
        )
        n = final.n_systems
        positions = _split(final.positions, final.system_idx, n)
        momenta = _split(final.momenta, final.system_idx, n)
        forces = _split(final.forces, final.system_idx, n)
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
