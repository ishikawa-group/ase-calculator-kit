"""ase-calculator-kit: a unified ASE calculator factory.

Call supported MLIP and DFT ASE calculators from one public factory::

    from ase_calculator_kit import get_calculator
    atoms.calc = get_calculator("uma", task="omat")
    atoms.calc = get_calculator("vasp", config="examples/dft/vasp_pbe_static.yaml")
    energy = atoms.get_potential_energy()

Evaluate, relax or run MD on many structures at once with torch-sim::

    from ase_calculator_kit import batch_relax, get_batch_calculator
    model = get_batch_calculator("sevennet", modal="matpes_pbe", dispersion=True)
    relaxed = batch_relax(atoms_list, model, fmax=0.05)
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .batch import batch_md, batch_relax, batch_singlepoint, to_batch_state
from .config import resolve_calculator_config
from .dispersion import DispersionPolicy, get_dispersion_policy
from .errors import (
    BatchNotSupportedError,
    CalculatorKitError,
    DispersionError,
    MissingDependencyError,
)
from .factory import (
    attach_calculator,
    available_calculators,
    available_dft_calculators,
    available_mlip_models,
    available_models,
    get_batch_calculator,
    get_calculator,
    get_dft_calculator,
    get_mlip_calculator,
)

try:
    __version__ = version("ase-calculator-kit")
except PackageNotFoundError:  # not installed (e.g. running from a source tree)
    __version__ = "0.0.0"

__all__ = [
    "get_calculator",
    "get_mlip_calculator",
    "get_dft_calculator",
    "get_batch_calculator",
    "batch_singlepoint",
    "batch_relax",
    "batch_md",
    "to_batch_state",
    "attach_calculator",
    "available_calculators",
    "available_models",
    "available_mlip_models",
    "available_dft_calculators",
    "resolve_calculator_config",
    "DispersionPolicy",
    "get_dispersion_policy",
    "CalculatorKitError",
    "MissingDependencyError",
    "DispersionError",
    "BatchNotSupportedError",
    "__version__",
]
