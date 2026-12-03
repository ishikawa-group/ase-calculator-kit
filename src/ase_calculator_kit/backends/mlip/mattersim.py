"""MatterSim backend (https://github.com/microsoft/mattersim)."""

from __future__ import annotations

from typing import Any

from ase.calculators.calculator import Calculator

from ...device import resolve_device
from ...dispersion import precheck_dispersion_xc, wrap_with_d3
from ...errors import MissingDependencyError
from .._batch import load_torchsim
from ..base import BaseBackend

#: Friendly model keys -> checkpoint file names shipped with MatterSim.
_MODEL_TO_LOAD_PATH = {
    "1M": "MatterSim-v1.0.0-1M.pth",
    "5M": "MatterSim-v1.0.0-5M.pth",
    "MatterSim-v1.0.0-1M": "MatterSim-v1.0.0-1M.pth",
    "MatterSim-v1.0.0-5M": "MatterSim-v1.0.0-5M.pth",
}
_DEFAULT_MODELS = {"1M", "MatterSim-v1.0.0-1M"}

#: Measured with mattersim 1.2.5 on an H100: for a rattled molecule("H2O")
#: with pbc=False the torch-sim wrapper's own placeholder box gave 7 graph
#: edges instead of 6 and a NaN energy, while the ASE path returned
#: -14.0715 eV; the same molecule shifted by +5 Angstrom matched it. Refused
#: rather than worked around (invariant 13): the cause is upstream.
NONPERIODIC_BATCH_ERROR = (
    "MatterSim's batch model does not take structures with no periodic axis: "
    "mattersim's torch-sim wrapper (checked with 1.2.5) builds their "
    "placeholder box itself, and for a rattled water molecule it returned a "
    "NaN energy where the ASE path returns a number. Compute gas-phase "
    "molecules with get_calculator('mattersim'); slabs and bulk are fine."
)


def _policy_key(model: str) -> str:
    if model in {"1M", "MatterSim-v1.0.0-1M"}:
        return "1M"
    if model in {"5M", "MatterSim-v1.0.0-5M"}:
        return "5M"
    return "default"


def _checkpoint(model: str, load_path: str | None) -> str | None:
    """The ``load_path`` to pass upstream, or ``None`` for MatterSim's own default."""
    resolved = load_path or _MODEL_TO_LOAD_PATH.get(model)
    if load_path is not None or model not in _DEFAULT_MODELS:
        if resolved is None:
            raise ValueError(
                f"Unknown MatterSim model '{model}'. Use '1M', '5M', or pass "
                "an explicit load_path."
            )
        return resolved
    return None


class MatterSimBackend(BaseBackend):
    name = "mattersim"

    def create_calculator(
        self,
        *,
        device: str = "auto",
        model: str = "1M",
        load_path: str | None = None,
        dispersion: bool = False,
        dispersion_xc: str | None = None,
        dispersion_damping: str | None = None,
        dispersion_cutoff: float | None = None,
        dispersion_cutoff_smoothing: str | None = None,
        **kwargs,
    ) -> Calculator:
        """Create a :class:`mattersim.forcefield.MatterSimCalculator`.

        Parameters
        ----------
        device:
            ``"auto"`` (cuda > mps > cpu), or explicit ``"cuda"`` / ``"mps"`` /
            ``"cpu"``. MatterSim supports Apple Silicon ``"mps"``.
        model:
            ``"1M"`` (default, fast screening) or ``"5M"`` (more accurate).
            Keep the checkpoint fixed across a campaign.
        load_path:
            Explicit checkpoint path; overrides ``model``. When ``model="1M"``
            and no ``load_path`` is given, MatterSim's default 1M checkpoint is
            used (no ``load_path`` passed).
        dispersion, dispersion_xc:
            Add a Grimme-D3(BJ) correction (MatterSim is PBE, so ``xc="pbe"`` by
            default). See ``docs/models.md``.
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
        key = _policy_key(model)
        # Validate the dispersion policy before loading the model (fail fast).
        d3_xc = precheck_dispersion_xc(
            self.name, key, dispersion=dispersion, dispersion_xc=dispersion_xc,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )
        resolved_device = resolve_device(device, allow_mps=True)

        try:
            from mattersim.forcefield import MatterSimCalculator
        except ImportError as exc:  # pragma: no cover - exercised via tests with mocks
            raise MissingDependencyError("MatterSim") from exc

        params: dict = {"device": resolved_device}

        resolved = _checkpoint(model, load_path)
        if resolved is not None:
            params["load_path"] = resolved

        params.update(kwargs)
        bare = MatterSimCalculator(**params)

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
        model: str = "1M",
        load_path: str | None = None,
        dispersion: bool = False,
        dispersion_xc: str | None = None,
        dispersion_damping: str | None = None,
        dispersion_cutoff: float | None = None,
        dispersion_cutoff_smoothing: str | None = None,
        **kwargs,
    ) -> Any:
        """Create MatterSim's torch-sim wrapper for batched runs.

        The checkpoint and D3 policy are chosen as in :meth:`create_calculator`;
        extra keywords go to ``mattersim.torchsim.TorchSimWrapper``.
        ``device="mps"`` is refused until a batch run there has been measured.

        Structures with no periodic axis (gas-phase molecules) are refused:
        the wrapper puts them in a placeholder box itself, and for a rattled
        ``molecule("H2O")`` that produced a NaN energy where the ASE path
        returns a number. Compute molecules with :meth:`create_calculator`;
        slabs and bulk are unaffected.
        """
        d3_xc = precheck_dispersion_xc(
            self.name, _policy_key(model), dispersion=dispersion,
            dispersion_xc=dispersion_xc,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )
        resolved = _checkpoint(model, load_path)
        resolved_device = resolve_device(device, allow_mps=False)
        torchsim = load_torchsim()
        try:
            from mattersim.forcefield.potential import Potential
            from mattersim.torchsim import TorchSimWrapper
        except ImportError as exc:  # pragma: no cover - exercised via tests with mocks
            raise MissingDependencyError("MatterSim") from exc

        load = {"load_path": resolved} if resolved is not None else {}
        potential = Potential.from_checkpoint(device=resolved_device, **load)
        base = TorchSimWrapper(potential, device=resolved_device, **kwargs)
        return torchsim.wrap_batch_model(
            base,
            settings={"backend": self.name, "model": model, "load_path": resolved},
            d3_xc=d3_xc,
            device=resolved_device,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
            nonperiodic_error=NONPERIODIC_BATCH_ERROR,
        )
