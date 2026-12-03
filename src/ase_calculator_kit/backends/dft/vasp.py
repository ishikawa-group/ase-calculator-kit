"""VASP backend using ASE's Vasp calculator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ase.calculators.calculator import Calculator

from ...config import (
    resolve_calculator_config, validate_external_dft_config, write_resolved_config_file,
)
from ..base import BaseBackend


class VaspBackend(BaseBackend):
    name = "vasp"
    batch_unsupported_reason = (
        "DFT backends run an external program or PySCF one structure "
        "at a time; batch mode is for MLIPs."
    )

    def create_calculator(
        self,
        *,
        config: str | Path | dict[str, Any],
        overrides: dict[str, Any] | None = None,
        write_resolved_config: bool = False,
    ) -> Calculator:
        """Create an ASE :class:`ase.calculators.vasp.Vasp` from config."""
        from ase.calculators.vasp import Vasp

        resolved = resolve_calculator_config(
            "vasp",
            config=config,
            overrides=overrides,
        )
        validate_external_dft_config(resolved, "vasp")
        profile = resolved.get("profile", {})
        if "command" not in profile:
            raise ValueError("VASP config requires profile.command.")

        parameters = resolved.get("parameters", {})
        directory = resolved.get("directory", ".")

        calculator = Vasp(
            command=profile["command"],
            directory=directory,
            txt=profile.get("txt", "vasp.out"),
            **parameters,
        )
        if write_resolved_config:
            write_resolved_config_file(resolved, directory)
        return calculator
