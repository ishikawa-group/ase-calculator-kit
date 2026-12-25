"""torch-sim adapters behind :func:`ase_calculator_kit.get_batch_calculator`.

This module imports ``torch`` and ``torch_sim`` at the top, so nothing else in
the package imports it at module level (invariant 3): the factory and the
``batch_*`` helpers import it inside the call, after which a missing
installation surfaces as :class:`~ase_calculator_kit.errors.MissingDependencyError`.

Two models live here.

``KitBatchModel``
    Wraps the upstream torch-sim model (each backend package ships its own) and
    adds two things the kit owns: the D3 term, and a refusal to evaluate a
    molecular model on a state that carries no charge and spin. fairchem's and
    MACE's torch-sim interfaces fill a missing charge with 0 and a missing spin
    with 0 or 1 instead of raising, which is the neutral fallback this package
    has refused since 0.5.10; ``ts.optimize(system=atoms_list, ...)`` builds
    exactly such a state, because torch-sim reads no ``atoms.info`` by default.

``TorchDFTD3BatchModel``
    The same torch-dftd ``DFTD3Module`` the ASE path wraps in
    ``TorchDFTD3Calculator`` — same parameters, float32, bidirectional edges,
    PFP's 14 Å cutoff with polynomial smoothing by default — evaluated on a
    whole batch at once. Only the neighbour list differs: torch-sim's
    ``torchsim_nl`` runs on the GPU, where torch-dftd's ASE calculator builds
    it on the CPU with pymatgen/ASE. Both enumerate the same directed pairs
    within the cutoff, so ``dispersion=True`` means one thing in both modes.
"""

from __future__ import annotations

from typing import Any

import torch
import torch_sim as ts  # noqa: F401  (import check: torch-sim must be importable)
from torch_sim.models.interface import ModelInterface
from torch_sim.neighbors import torchsim_nl

from .dispersion import (
    resolve_dispersion_cutoff,
    resolve_dispersion_cutoff_smoothing,
    resolve_dispersion_damping,
)
from .errors import DispersionError

_MECHANICAL_KEYS = ("energy", "forces", "stress")


class _SharedPbcState:
    """A state as torch-sim 0.6 presented it: ``pbc`` is one ``(3,)`` triple.

    torch-sim 0.7 stores one triple per system. Everything else is read from
    the wrapped state, which is not changed.
    """

    def __init__(self, state) -> None:
        self._state = state
        self.pbc = state.pbc[0]
        if bool((state.pbc != self.pbc).any()):
            raise ValueError(
                "This model takes one pbc for the whole batch. Run each pbc "
                "group on its own, as the batch_* helpers do."
            )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._state, name)


def _check_electronic_state(state) -> None:
    """Refuse a state that carries no explicit, consistent charge and spin.

    ``spin`` is the multiplicity 2S+1 here, as in ``atoms.info`` and in the
    fairchem, MACE and orb torch-sim interfaces.
    """
    if not (state.has_extras("charge") and state.has_extras("spin")):
        raise ValueError(
            "This model needs the total charge and spin multiplicity of every "
            "structure, and the torch-sim state carries none: torch-sim reads "
            "no atoms.info by default, and the upstream interface would then "
            "silently compute a neutral system. Build the state with "
            "ase_calculator_kit.to_batch_state(atoms_list, model), or use "
            "batch_singlepoint / batch_relax / batch_md, which read "
            "atoms.info['charge'] and atoms.info['spin'] (multiplicity)."
        )
    charge = state.charge.reshape(-1)
    spin = state.spin.reshape(-1)
    if not (torch.equal(charge, charge.round()) and torch.equal(spin, spin.round())):
        raise ValueError("Batch charge and spin multiplicity must be integers.")
    if bool((spin < 1).any()):
        raise ValueError("Batch spin is the multiplicity 2S+1 and must be >= 1.")
    protons = torch.zeros(state.n_systems, dtype=torch.long, device=state.device)
    protons.scatter_add_(0, state.system_idx, state.atomic_numbers.long())
    electrons = protons - charge.long()
    unpaired = spin.long() - 1
    if bool(((electrons < unpaired) | ((electrons - unpaired) % 2 != 0)).any()):
        raise ValueError(
            "Batch charge and spin multiplicity are inconsistent with the "
            "electron count of at least one structure."
        )


class TorchDFTD3BatchModel(ModelInterface):
    """Grimme D3 from torch-dftd, evaluated on a whole torch-sim batch.

    Parameters mirror :func:`ase_calculator_kit.dispersion.wrap_with_d3`.
    Forces come from autograd on the positions and stress from autograd on a
    homogeneous strain, ``sigma = (1/V) dE/d(epsilon)``: the ASE sign
    convention, which torch-sim follows too. Stress is returned only for a
    state with at least one periodic axis, matching torch-dftd's ASE
    calculator, which has no cell to normalise by otherwise.
    """

    def __init__(
        self,
        *,
        xc: str,
        device: str | torch.device,
        dtype: torch.dtype,
        damping: str | None = None,
        cutoff: float | None = None,
        cutoff_smoothing: str | None = None,
        compute_stress: bool = True,
    ) -> None:
        super().__init__()
        try:
            from torch_dftd.dftd3_xc_params import get_dftd3_default_params
            from torch_dftd.nn.dftd3_module import DFTD3Module
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise DispersionError(
                "Dispersion requires 'torch-dftd'. Install it with: "
                "pip install 'ase-calculator-kit[dispersion]'"
            ) from exc
        from ase.units import Bohr

        self.damping = resolve_dispersion_damping(damping)
        self.xc = xc
        self.cutoff = resolve_dispersion_cutoff(cutoff)
        self.cutoff_smoothing = resolve_dispersion_cutoff_smoothing(cutoff_smoothing)
        self._device = torch.device(device)
        self._dtype = dtype
        self._compute_forces = True
        self._compute_stress = compute_stress
        self._memory_scales_with = "n_atoms_x_density"
        # The ASE path's TorchDFTD3Calculator defaults: float32, bidirectional
        # edges, cnthr 40 Bohr (torch-dftd clamps it to the cutoff itself).
        self._work_dtype = torch.float32
        params = get_dftd3_default_params(self.damping, xc, old=False)
        self.module = DFTD3Module(
            params,
            cutoff=self.cutoff,
            cnthr=40.0 * Bohr,
            abc=False,
            dtype=self._work_dtype,
            bidirectional=True,
            cutoff_smoothing=self.cutoff_smoothing,
        ).to(self._device)

    def forward(self, state, **kwargs: Any) -> dict[str, torch.Tensor]:
        compute_stress = bool(kwargs.get("compute_stress", self._compute_stress))
        work = self._work_dtype
        system_idx = state.system_idx
        n_systems = state.n_systems
        pbc = state.pbc
        periodic = bool(torch.as_tensor(pbc).any())
        compute_stress = compute_stress and periodic

        positions = state.positions.detach().to(work)
        cell = state.row_vector_cell.detach().to(work)
        edge_index, edge_system, unit_shifts = torchsim_nl(
            positions, cell, pbc,
            torch.tensor(self.cutoff, dtype=work, device=positions.device),
            system_idx,
        )
        unit_shifts = unit_shifts.to(work)

        with torch.enable_grad():
            positions = positions.clone().requires_grad_(True)
            inputs = [positions]
            if compute_stress:
                strain = torch.zeros(
                    (n_systems, 3, 3), dtype=work, device=positions.device,
                    requires_grad=True,
                )
                inputs.append(strain)
                deform = torch.eye(3, dtype=work, device=positions.device) + 0.5 * (
                    strain + strain.transpose(1, 2)
                )
                pos_d = torch.bmm(positions.unsqueeze(1), deform[system_idx]).squeeze(1)
                cell_d = torch.bmm(cell, deform)
            else:
                pos_d, cell_d = positions, cell
            shift_pos = torch.bmm(
                unit_shifts.unsqueeze(1), cell_d[edge_system]
            ).squeeze(1)
            energy = self.module.calc_energy_batch(
                state.atomic_numbers.long(),
                pos_d,
                edge_index,
                cell=cell_d,
                pbc=None,
                shift_pos=shift_pos,
                batch=system_idx,
                batch_edge=edge_system,
                damping=self.damping,
            )
            grads = torch.autograd.grad(energy.sum(), inputs)

        out = {
            "energy": energy.detach().to(self._dtype),
            "forces": (-grads[0]).detach().to(self._dtype),
        }
        if compute_stress:
            volume = torch.linalg.det(cell).abs().view(-1, 1, 1)
            out["stress"] = (grads[1] / volume).detach().to(self._dtype)
        return out


class KitBatchModel(ModelInterface):
    """The model :func:`get_batch_calculator` returns.

    A torch-sim :class:`ModelInterface`, so it goes straight into
    ``ts.static`` / ``ts.optimize`` / ``ts.integrate``. ``settings`` records
    the resolved selection (backend, model, modal/task/head, accelerator,
    dispersion) for provenance; ``base`` is the upstream model and ``d3`` the
    dispersion term, or ``None``.
    """

    def __init__(
        self,
        base: ModelInterface,
        *,
        settings: dict[str, Any],
        d3: TorchDFTD3BatchModel | None = None,
        requires_charge_spin: bool = False,
        extras: dict[str, str] | None = None,
        molecule_cell_padding: float | None = None,
        nonperiodic_error: str | None = None,
        shared_pbc: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        self.d3 = d3
        self.settings = dict(settings)
        self.requires_charge_spin = requires_charge_spin
        #: ``{torch-sim extras key: atoms.info key}`` read by to_batch_state.
        self.extras = dict(extras or {})
        #: When set, to_batch_state gives a structure with no periodic axis and
        #: a degenerate cell a placeholder box this much larger than the
        #: molecule (Angstrom), without moving atoms. Only for upstream models
        #: that need a finite cell even when nothing is periodic.
        self.molecule_cell_padding = molecule_cell_padding
        #: When set, a structure with no periodic axis is refused with this
        #: message, by to_batch_state and here: for an upstream torch-sim
        #: interface measured to compute such structures wrongly.
        self.nonperiodic_error = nonperiodic_error
        #: When set, the upstream interface reads ``state.pbc`` as the single
        #: triple of torch-sim 0.6 and fails on the per-system one of 0.7.
        self.shared_pbc = shared_pbc
        self._device = base.device
        self._dtype = base.dtype
        self._memory_scales_with = getattr(base, "memory_scales_with", "n_atoms_x_density")

    @property
    def compute_forces(self) -> bool:
        return bool(self.base.compute_forces)

    @compute_forces.setter
    def compute_forces(self, value: bool) -> None:
        self.base.compute_forces = value

    @property
    def compute_stress(self) -> bool:
        return bool(self.base.compute_stress)

    @compute_stress.setter
    def compute_stress(self, value: bool) -> None:
        self.base.compute_stress = value

    def forward(self, state, **kwargs: Any) -> dict[str, torch.Tensor]:
        if self.nonperiodic_error and not bool(torch.as_tensor(state.pbc).any()):
            raise ValueError(self.nonperiodic_error)
        if self.requires_charge_spin:
            _check_electronic_state(state)
        if state.device != self._device:
            state = state.to(self._device)
        base_state = state
        if self.shared_pbc and state.pbc.ndim == 2:  # torch-sim 0.7
            base_state = _SharedPbcState(state)
        out = dict(self.base(base_state, **kwargs))
        if self.d3 is not None:
            extra = self.d3(state, compute_stress=self.compute_stress and "stress" in out)
            for key in _MECHANICAL_KEYS:
                if key in out and key in extra:
                    out[key] = out[key] + extra[key].to(out[key].dtype)
        return out

    def extra_repr(self) -> str:
        return ", ".join(f"{k}={v!r}" for k, v in self.settings.items())


def wrap_batch_model(
    base: ModelInterface,
    *,
    settings: dict[str, Any],
    d3_xc: str | None,
    device: str,
    dispersion_damping: str | None = None,
    dispersion_cutoff: float | None = None,
    dispersion_cutoff_smoothing: str | None = None,
    requires_charge_spin: bool = False,
    extras: dict[str, str] | None = None,
    molecule_cell_padding: float | None = None,
    nonperiodic_error: str | None = None,
    shared_pbc: bool = False,
) -> KitBatchModel:
    """Combine an upstream torch-sim model with the kit's D3 and state checks."""
    d3 = None
    if d3_xc is not None:
        d3 = TorchDFTD3BatchModel(
            xc=d3_xc,
            device=base.device,
            dtype=base.dtype,
            damping=dispersion_damping,
            cutoff=dispersion_cutoff,
            cutoff_smoothing=dispersion_cutoff_smoothing,
        )
        settings = {
            **settings,
            "dispersion": {
                "xc": d3_xc,
                "damping": d3.damping,
                "cutoff": d3.cutoff,
                "cutoff_smoothing": d3.cutoff_smoothing,
            },
        }
    settings = {**settings, "device": device}
    return KitBatchModel(
        base,
        settings=settings,
        d3=d3,
        requires_charge_spin=requires_charge_spin,
        extras=extras,
        molecule_cell_padding=molecule_cell_padding,
        nonperiodic_error=nonperiodic_error,
        shared_pbc=shared_pbc,
    )
