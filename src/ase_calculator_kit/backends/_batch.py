"""Lazy access to the torch-sim adapters, shared by the backends."""

from __future__ import annotations

import importlib
from types import ModuleType

from ..errors import MissingDependencyError


def load_torchsim() -> ModuleType:
    """Import :mod:`ase_calculator_kit._torchsim`, or explain what to install.

    torch-sim is optional (the ``batch`` extra) and pulls in torch, so it is
    imported only when a batch model is actually requested (invariant 3).
    """
    try:
        return importlib.import_module("ase_calculator_kit._torchsim")
    except ImportError as exc:
        raise MissingDependencyError("torch-sim-atomistic") from exc
