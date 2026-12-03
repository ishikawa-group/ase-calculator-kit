"""The public factory: build an ASE calculator by name."""

from __future__ import annotations

from typing import Any

from ase import Atoms
from ase.calculators.calculator import Calculator

from .registry import BACKENDS, DFT_BACKENDS, MLIP_BACKENDS

_DFT_ALLOWED_KWARGS = {"config", "overrides", "write_resolved_config"}


def get_calculator(name: str, **kwargs) -> Calculator:
    """Create an ASE calculator for a supported MLIP or DFT backend.

    Parameters
    ----------
    name:
        One of ``available_calculators()``. Case-insensitive.
    **kwargs:
        MLIP backends accept lightweight backend-specific options such as
        ``device=`` and ``model=``. DFT backends accept only ``config=`` plus
        optional ``overrides=`` and ``write_resolved_config=``.

    Examples
    --------
    >>> calc = get_calculator("chgnet", device="mps")
    >>> calc = get_calculator("sevennet", model="7net-omni", modal="mpa")
    >>> calc = get_calculator("mattersim", model="5M")
    >>> calc = get_calculator("nequip", model="L")
    >>> calc = get_calculator("uma", model="uma-s-1p2", task="omat")
    >>> calc = get_calculator("vasp", config="examples/dft/vasp_pbe_static.yaml")
    """
    key = name.lower()
    try:
        backend_cls = BACKENDS[key]
    except KeyError as exc:
        valid = ", ".join(sorted(BACKENDS))
        raise ValueError(
            f"Unknown calculator '{name}'. Available calculators: {valid}"
        ) from exc
    if key in DFT_BACKENDS:
        _validate_dft_kwargs(key, kwargs)
    return backend_cls().create_calculator(**kwargs)


def get_batch_calculator(name: str, **kwargs) -> Any:
    """Create a torch-sim model that evaluates many structures per call.

    The batch counterpart of :func:`get_calculator` for MLIPs: the same name
    and the same selection keywords (``model=``, ``modal=``, ``task=``,
    ``head=``, ``device=``, ``dispersion=`` ...) with the same validation, but
    the result is a torch-sim ``ModelInterface`` rather than an ASE
    calculator. Pass it to :func:`~ase_calculator_kit.batch_singlepoint`,
    :func:`~ase_calculator_kit.batch_relax` or
    :func:`~ase_calculator_kit.batch_md`, or to ``ts.static`` /
    ``ts.optimize`` / ``ts.integrate`` with a state from
    :func:`~ase_calculator_kit.to_batch_state`.

    ``dispersion=True`` adds the same torch-dftd D3 as :func:`get_calculator`
    (14 Angstrom, polynomial smoothing by default), evaluated for the whole
    batch at once. Requires the ``batch`` extra plus the backend's own.

    Examples
    --------
    >>> model = get_batch_calculator("sevennet", modal="matpes_pbe", dispersion=True)
    >>> model = get_batch_calculator("uma", task="omat")

    Raises
    ------
    BatchNotSupportedError
        For backends without a torch-sim interface (CHGNet, MatGL) and for
        DFT backends; the message gives the reason.
    """
    key = name.lower()
    try:
        backend_cls = BACKENDS[key]
    except KeyError as exc:
        valid = ", ".join(sorted(BACKENDS))
        raise ValueError(
            f"Unknown calculator '{name}'. Available calculators: {valid}"
        ) from exc
    return backend_cls().create_batch_model(**kwargs)


def get_mlip_calculator(name: str, **kwargs) -> Calculator:
    """Create an ASE calculator for a supported MLIP."""
    key = name.lower()
    try:
        backend_cls = MLIP_BACKENDS[key]
    except KeyError as exc:
        valid = ", ".join(sorted(MLIP_BACKENDS))
        raise ValueError(
            f"Unknown MLIP calculator '{name}'. Available: {valid}"
        ) from exc
    return backend_cls().create_calculator(**kwargs)


def get_dft_calculator(name: str, **kwargs) -> Calculator:
    """Create an ASE calculator for a supported DFT backend."""
    key = name.lower()
    try:
        backend_cls = DFT_BACKENDS[key]
    except KeyError as exc:
        valid = ", ".join(sorted(DFT_BACKENDS))
        raise ValueError(
            f"Unknown DFT calculator '{name}'. Available: {valid}"
        ) from exc
    _validate_dft_kwargs(key, kwargs)
    return backend_cls().create_calculator(**kwargs)


def attach_calculator(atoms: Atoms, name: str, **kwargs) -> Atoms:
    """Attach a calculator to ``atoms`` and return the same ``atoms`` object."""
    atoms.calc = get_calculator(name, **kwargs)
    return atoms


def available_models() -> list[str]:
    """Return the sorted list of accepted calculator names."""
    return sorted(BACKENDS)


def available_calculators() -> list[str]:
    """Return the sorted list of accepted calculator names."""
    return available_models()


def available_mlip_models() -> list[str]:
    """Return the sorted list of accepted MLIP calculator names."""
    return sorted(MLIP_BACKENDS)


def available_dft_calculators() -> list[str]:
    """Return the sorted list of accepted DFT calculator names."""
    return sorted(DFT_BACKENDS)


def _validate_dft_kwargs(name: str, kwargs: dict) -> None:
    unexpected = set(kwargs) - _DFT_ALLOWED_KWARGS
    if unexpected:
        raise TypeError(
            f"DFT calculator '{name}' accepts only config=, overrides=, "
            f"and write_resolved_config=. Unexpected arguments: "
            f"{sorted(unexpected)}"
        )

    if "config" not in kwargs:
        raise TypeError(
            f"DFT calculator '{name}' requires config=. "
            f"Example: get_calculator('{name}', config='examples/dft/{name}.yaml')"
        )
