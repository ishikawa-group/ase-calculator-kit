"""UnifyMLIP backend (https://github.com/ishikawa-group/unifymlip)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ase.calculators.calculator import Calculator

from ...device import resolve_device
from ...dispersion import precheck_dispersion_xc, wrap_with_d3
from ...errors import MissingDependencyError
from .._batch import load_torchsim
from ..base import BaseBackend

#: Policy key of a model whose recorded functional already carries dispersion.
_INCLUDED_KEY = "dispersion-included"

#: Policy key of a model folder that records no functional at all.
_UNRECORDED_KEY = "functional-not-recorded"

#: Words in a functional's name that say dispersion is already part of it.
#:
#: UnifyMLIP names the functional of a fine-tuning set from the DFT settings,
#: for example ``PBE+D3(BJ)`` (VASP ``IVDW = 12``), ``PBE+TS``, ``PBE+MBD``,
#: ``optB88-vdW`` or ``PBE+vdW-DF``. ``v`` and ``vv10`` cover the VV10 nonlocal
#: term of functionals such as ``wB97M-V``.
_DISPERSION_WORDS = frozenset({"d2", "d3", "d4", "ts", "mbd", "vdw", "vv10", "v"})


def _policy_key(functional: str | None) -> str:
    """Return the dispersion-policy key for a model's recorded functional.

    A UnifyMLIP model is whatever the user fine-tuned, so its level of theory
    is not a property of a model name: it is the functional UnifyMLIP recorded
    with the model (``normalization.json``). The key is that name in lower
    case, except that every name carrying a dispersion term maps to one key,
    whose policy row refuses a second correction.
    """
    if functional is None:
        return _UNRECORDED_KEY

    lowered = functional.lower()
    words = re.split(r"[^a-z0-9=]+", lowered)
    for word in words:
        if word in _DISPERSION_WORDS or word.startswith("ivdw"):
            return _INCLUDED_KEY
    return lowered


def _load_potential(model: str | Path, device: str, options: dict[str, Any]) -> Any:
    """Load the model with UnifyMLIP itself and return its ``AutoPotential``."""
    if "functional" in options:
        raise TypeError(
            "unifymlip takes no functional= here: the functional is read from "
            "the model. Use dispersion_xc= to choose the D3 parameters."
        )

    try:
        from unifymlip import AutoPotential
    except ImportError as exc:  # pragma: no cover - exercised via tests with mocks
        raise MissingDependencyError("unifymlip") from exc

    return AutoPotential.from_pretrained(model, device=device, **options)


class UnifyMLIPBackend(BaseBackend):
    name = "unifymlip"

    def create_calculator(
        self,
        *,
        model: str | Path,
        device: str = "auto",
        skin: float = 0.0,
        dispersion: bool = False,
        dispersion_xc: str | None = None,
        dispersion_damping: str | None = None,
        dispersion_cutoff: float | None = None,
        dispersion_cutoff_smoothing: str | None = None,
        **kwargs,
    ) -> Calculator:
        """Create UnifyMLIP's ASE calculator for a pretrained or fine-tuned model.

        Parameters
        ----------
        model:
            What UnifyMLIP accepts as a model: ``"pbe"`` or ``"r2scan"`` (a name
            in ``$UNIFYMLIP_MODELS_DIR``), a model folder, the folder written
            by ``unifymlip.finetune`` or a published model ID. Required.
        device:
            ``"auto"`` (default), ``"cpu"`` or ``"cuda"``. The string is passed
            to UnifyMLIP unchanged, so ``"auto"`` is UnifyMLIP's own choice: a
            CUDA setup it was tested on, else the CPU. ``"mps"`` is refused
            here until it has been measured through this package.
        skin:
            Verlet skin in angstrom for reusing the model's neighbour list;
            0 (default) rebuilds it for every calculation.
        dispersion, dispersion_xc:
            Optionally add Grimme-D3 with torch-dftd, as for every other
            backend. UnifyMLIP's models are trained without dispersion (MatPES
            PBE and r2SCAN), but a fine-tuned model follows its own data: the
            policy is therefore keyed by the functional recorded with the model.
            ``PBE``, ``PBE+U`` and ``r2SCAN`` get their D3 parameters; a name
            that carries a dispersion term (``PBE+D3(BJ)``, ``optB88-vdW`` ...)
            is refused, because the model already reproduces dispersion; any
            other functional needs an explicit ``dispersion_xc``.
        dispersion_damping:
            ``"bj"`` (Becke-Johnson, the default) or ``"zero"``.
        dispersion_cutoff, dispersion_cutoff_smoothing:
            The D3 term's numerical settings. They default to PFP's 14 Å
            and ``"poly"``. See ``ase_calculator_kit.dispersion.DEFAULT_CUTOFF``.
        **kwargs:
            Forwarded to ``unifymlip.AutoPotential.from_pretrained`` (``dtype``,
            ``neighbor_backend``, ``kernel_backend``, ``local_files_only`` ...).

        Notes
        -----
        The dispersion policy is checked after the model is loaded, not before
        as for the other backends: the functional is stored in the model folder
        and UnifyMLIP is what reads it. Its models are small, so the check is
        still quick.
        """
        resolve_device(device)
        potential = _load_potential(model, device, kwargs)

        d3_xc = precheck_dispersion_xc(
            self.name,
            _policy_key(potential.functional),
            dispersion=dispersion,
            dispersion_xc=dispersion_xc,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )

        bare = potential.calculator(skin=skin)

        if d3_xc is not None:
            return wrap_with_d3(
                bare, xc=d3_xc, device=str(potential.device),
                damping=dispersion_damping,
                cutoff=dispersion_cutoff,
                cutoff_smoothing=dispersion_cutoff_smoothing,
            )
        return bare

    def create_batch_model(
        self,
        *,
        model: str | Path,
        device: str = "auto",
        skin: float = 0.0,
        compute_forces: bool = True,
        compute_stress: bool = True,
        dispersion: bool = False,
        dispersion_xc: str | None = None,
        dispersion_damping: str | None = None,
        dispersion_cutoff: float | None = None,
        dispersion_cutoff_smoothing: str | None = None,
        **kwargs,
    ) -> Any:
        """Create UnifyMLIP's torch-sim model for batched runs.

        Loads the same model as :meth:`create_calculator` and applies the same
        dispersion policy before torch-sim is imported. ``compute_stress=False``
        skips the strain derivative for fixed-cell runs.
        """
        resolve_device(device)
        potential = _load_potential(model, device, kwargs)

        d3_xc = precheck_dispersion_xc(
            self.name,
            _policy_key(potential.functional),
            dispersion=dispersion,
            dispersion_xc=dispersion_xc,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )

        torchsim = load_torchsim()
        base = potential.torchsim_model(
            skin=skin, compute_forces=compute_forces, compute_stress=compute_stress
        )

        return torchsim.wrap_batch_model(
            base,
            settings={
                "backend": self.name,
                "model": str(model),
                "functional": potential.functional,
            },
            d3_xc=d3_xc,
            device=str(potential.device),
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )
