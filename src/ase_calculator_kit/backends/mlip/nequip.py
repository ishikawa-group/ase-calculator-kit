"""NequIP OAM backend (https://www.nequip.net/)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ase.calculators.calculator import Calculator

from ...device import resolve_device
from ...dispersion import precheck_dispersion_xc, wrap_with_d3
from ...errors import MissingDependencyError
from .._batch import load_torchsim
from ..base import BaseBackend

_MODEL_IDS = {
    "S": "mir-group/NequIP-OAM-S:0.1",
    "M": "mir-group/NequIP-OAM-M:0.1",
    "L": "mir-group/NequIP-OAM-L:0.1",
    "XL": "mir-group/NequIP-OAM-XL:0.1",
}


def _normalized_model_size(model: str) -> str:
    normalized = model.upper()
    if normalized not in _MODEL_IDS:
        valid = ", ".join(_MODEL_IDS)
        raise ValueError(f"Unknown NequIP OAM model '{model}'. Use one of: {valid}.")
    return normalized


def _load_target(model: str, model_path: str | Path | None) -> str:
    """Return either an explicit local model or NequIP's pinned OAM identifier."""
    return str(model_path) if model_path is not None else f"nequip.net:{_MODEL_IDS[model]}"


class NequIPBackend(BaseBackend):
    name = "nequip"

    def create_calculator(
        self,
        *,
        device: str = "auto",
        model: str = "L",
        model_path: str | Path | None = None,
        chemical_species_to_atom_type_map: dict[str, str] | bool | None = True,
        compile_mode: str = "eager",
        model_name: str = "sole_model",
        neighborlist_backend: str = "matscipy",
        allow_tf32: bool = False,
        dispersion: bool = False,
        dispersion_xc: str | None = None,
        dispersion_damping: str | None = None,
        dispersion_cutoff: float | None = None,
        dispersion_cutoff_smoothing: str | None = None,
        **kwargs,
    ) -> Calculator:
        """Create a NequIP ASE calculator for one of the OAM foundation models.

        Parameters
        ----------
        device:
            ``"auto"`` (cuda > cpu) or explicit ``"cuda"`` / ``"cpu"``. Apple
            Silicon ``"mps"`` is intentionally not enabled for NequIP OAM:
            local testing fails with ``Cannot convert a MPS Tensor to float64``
            because the packaged OAM models use float64 buffers and PyTorch MPS
            does not support float64.
        model:
            OAM model size: ``"S"``, ``"M"``, ``"L"`` (default), or ``"XL"``.
            Case-insensitive.
        model_path:
            Optional local ``.nequip.zip`` or checkpoint path. When omitted, the
            selected OAM model is loaded through NequIP's ``nequip.net:`` loader
            and cached by NequIP.
        chemical_species_to_atom_type_map:
            Passed to NequIP's ASE integration. ``True`` selects the identity
            map and silences the upstream fallback warning, which is correct for
            OAM model type names.
        compile_mode, model_name, neighborlist_backend, allow_tf32:
            Forwarded to NequIP's saved-model ASE loader.
        dispersion, dispersion_xc:
            Optionally add Grimme-D3(BJ). OAM uses PBE-level reference data, so
            the default D3 parameters are PBE; an explicit ``dispersion_xc``
            overrides that verified default.
        dispersion_damping:
            ``"bj"`` (Becke-Johnson, the default) or ``"zero"``. The two are
            separately fitted parameter sets. On molecule-metal systems the
            choice is not cosmetic: D3 does not screen a metal's C6
            coefficients, so for RPBE the two dampings differ by roughly a
            factor of two. Match the reference dataset when there is one --
            OC25, for example, is RPBE + D3 with zero damping.
        dispersion_cutoff, dispersion_cutoff_smoothing:
            The D3 term's numerical settings. They default to PFP's 14 Å
            and ``"poly"``, not torch-dftd's own 50.3 Å and ``"none"``,
            so that the correction added here is the same quantity PFP
            adds. See ``ase_calculator_kit.dispersion.DEFAULT_CUTOFF``.
        """
        normalized_model = _normalized_model_size(model)

        # Validate the dispersion policy before loading the model (fail fast).
        d3_xc = precheck_dispersion_xc(
            self.name,
            normalized_model,
            dispersion=dispersion,
            dispersion_xc=dispersion_xc,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )
        resolved_device = resolve_device(device)

        try:
            from nequip.integrations.ase import NequIPCalculator
        except ImportError as exc:  # pragma: no cover - exercised via tests with mocks
            raise MissingDependencyError("NequIP") from exc

        bare = NequIPCalculator._from_saved_model(
            _load_target(normalized_model, model_path),
            device=resolved_device,
            chemical_species_to_atom_type_map=chemical_species_to_atom_type_map,
            allow_tf32=allow_tf32,
            model_name=model_name,
            compile_mode=compile_mode,
            neighborlist_backend=neighborlist_backend,
            **kwargs,
        )

        if d3_xc is not None:
            return wrap_with_d3(
                bare, xc=d3_xc, device=resolved_device,
                damping=dispersion_damping,
                cutoff=dispersion_cutoff,
                cutoff_smoothing=dispersion_cutoff_smoothing,
            )
        return bare

    def create_batch_model(
        self,
        *,
        device: str = "auto",
        model: str = "L",
        model_path: str | Path | None = None,
        chemical_species_to_atom_type_map: dict[str, str] | bool | None = True,
        compile_mode: str = "eager",
        model_name: str = "sole_model",
        neighborlist_backend: str | None = None,
        allow_tf32: bool = False,
        dispersion: bool = False,
        dispersion_xc: str | None = None,
        dispersion_damping: str | None = None,
        dispersion_cutoff: float | None = None,
        dispersion_cutoff_smoothing: str | None = None,
        **kwargs,
    ) -> Any:
        """Create NequIP's torch-sim calculator for batched runs.

        Loads the same pinned OAM package (or ``model_path``) as
        :meth:`create_calculator`. ``neighborlist_backend=None`` keeps
        nequip's own default for its torch-sim integration; the neighbour list
        changes speed, not the result.
        """
        normalized_model = _normalized_model_size(model)
        d3_xc = precheck_dispersion_xc(
            self.name,
            normalized_model,
            dispersion=dispersion,
            dispersion_xc=dispersion_xc,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )
        resolved_device = resolve_device(device)
        torchsim = load_torchsim()
        try:
            from nequip.integrations.torchsim import NequIPTorchSimCalc
        except ImportError as exc:  # pragma: no cover - exercised via tests with mocks
            raise MissingDependencyError("NequIP") from exc

        options = dict(kwargs)
        if neighborlist_backend is not None:
            options["neighborlist_backend"] = neighborlist_backend
        base = NequIPTorchSimCalc._from_saved_model(
            _load_target(normalized_model, model_path),
            device=resolved_device,
            chemical_species_to_atom_type_map=chemical_species_to_atom_type_map,
            allow_tf32=allow_tf32,
            model_name=model_name,
            compile_mode=compile_mode,
            **options,
        )
        return torchsim.wrap_batch_model(
            base,
            settings={
                "backend": self.name,
                "model": normalized_model,
                "model_path": None if model_path is None else str(model_path),
                "allow_tf32": allow_tf32,
            },
            d3_xc=d3_xc,
            device=resolved_device,
            shared_pbc=True,  # nequip up to 0.19.2 expects torch-sim 0.6's (3,) pbc
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )
