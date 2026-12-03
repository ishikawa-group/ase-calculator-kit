"""Backend base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ase.calculators.calculator import Calculator

from ..errors import BatchNotSupportedError


class BaseBackend(ABC):
    """Abstract base for a calculator backend.

    Subclasses lazily import their underlying package inside
    :meth:`create_calculator` and raise
    :class:`ase_calculator_kit.errors.MissingDependencyError` if it is not
    installed.
    """

    #: Canonical backend name (e.g. ``"chgnet"`` or ``"vasp"``).
    name: str

    #: Why :meth:`create_batch_model` is unavailable; shown in the error.
    batch_unsupported_reason: str = (
        "no torch-sim interface is wired up for this backend."
    )

    @abstractmethod
    def create_calculator(self, **kwargs) -> Calculator:
        """Build and return a fresh ASE calculator."""
        raise NotImplementedError

    def create_batch_model(self, **kwargs) -> Any:
        """Build a torch-sim model for batched evaluation.

        Backends with a batch mode override this; the default refuses with
        :class:`~ase_calculator_kit.errors.BatchNotSupportedError` naming the
        reason, so an unsupported request never falls back to something else.
        """
        raise BatchNotSupportedError(
            f"'{self.name}' has no batch mode: {self.batch_unsupported_reason} "
            "Use get_calculator() with ASE for this backend."
        )
