"""Instance-local split for UMA's per-system MOLE layers in batch mode.

User-authorized for 0.7.0, like the MatGL adapters: it changes how a batch is
cut into systems, never the arithmetic or the weights.

fairchem's ``"batch"`` preset keeps UMA's mixture-of-linear-experts layers
unmerged (``MOLE``, the PyTorch variant; the ``MOLEDGL`` variant needs
``fairchem_cpp``, which is not on PyPI) and checkpoints activations in blocks
of 131 072 edges. For every block, ``MOLE.forward`` walks all systems of the
batch in Python and applies each overlapping system's mixed weights to
``x[start:end]``. Autograd turns every such slice into a zero tensor the size
of the whole block plus an addition, so the backward pass behind the forces
grows with the number of systems per block times the block: measured on an
H100 MIG slice, UMA's time per slab rose from 18 ms at 8 slabs to 35 ms at 64
and 37 ms at 256.

Here the overlaps are found with NumPy and ``torch.split`` hands out the same
pieces; its backward is one concatenation. Each system still goes through the
same ``linear_with_folded_batch`` call with the same weights. On the GPU the
results differed from upstream's as much as upstream's differ between two
runs (forces up to 1.2e-3 against 9.2e-4 eV/Å, from non-deterministic
scatter-adds), and the time per slab stayed at 13 ms from 32 slabs to 256
(``tests/gpu/tsubame_profile_070_batch.py --parts mole``).

The split is bound to the MOLE instances of one kit model only, after the
installed fairchem-core version and the source of ``MOLE.forward`` have been
recognised. Anything else keeps the upstream method, with a warning.
"""

from __future__ import annotations

import hashlib
import inspect
import textwrap
import types
import warnings
from importlib.metadata import PackageNotFoundError, version

#: fairchem-core versions whose ``MOLE.forward`` was read and measured.
SUPPORTED_VERSIONS = ("2.24.0", "2.27.0")
#: sha256 of ``textwrap.dedent(inspect.getsource(MOLE.forward))`` in them.
FORWARD_SHA256 = "610e150fed38bd77b6ca371b88ae6d49cef1c373107f4e7d553e1a591737b470"


def _overlaps(sizes, start: int, length: int):
    """Systems overlapping edges ``[start, start + length)`` and how many each has there."""
    import numpy as np

    ends = np.cumsum(np.asarray(sizes, dtype=np.int64))
    begins = ends - np.asarray(sizes, dtype=np.int64)
    counts = np.minimum(ends, start + length) - np.maximum(begins, start)
    systems = np.flatnonzero(counts > 0)
    return systems.tolist(), counts[systems].tolist()


def _split_forward(self, x):
    """``MOLE.forward`` with ``torch.split`` in place of per-system slicing.

    Systems with no edge in this block contribute an empty piece upstream and
    nothing here, which leaves the concatenation unchanged. An input the
    sizes do not account for goes to the upstream method, which asserts.
    """
    import torch

    from fairchem.core.models.uma.nn.matmul import linear_with_folded_batch

    tensors = self.global_mole_tensors
    sizes = tensors.mole_sizes
    if torch.is_tensor(sizes):  # on the GPU for the heads' MOLE (atoms per system)
        sizes = sizes.detach().cpu().numpy()
    systems, counts = _overlaps(sizes, int(tensors.ac_start_idx), x.shape[0])
    if not systems or sum(counts) != x.shape[0]:
        return type(self).forward(self, x)
    with torch.autocast(device_type=self.weights.device.type, enabled=False):
        weights = torch.einsum(
            "eoi, be->boi", self.weights, tensors.expert_mixing_coefficients
        )
    pieces = torch.split(x, counts, dim=0)
    return torch.concatenate(
        [
            linear_with_folded_batch(piece, weights[n], bias=self.bias)
            for n, piece in zip(systems, pieces)
        ],
        dim=0,
    )


def _unsupported_reason(mole_class) -> str | None:
    try:
        installed = version("fairchem-core")
    except PackageNotFoundError:  # pragma: no cover - backend import would fail first
        return "fairchem-core is not installed"
    if installed not in SUPPORTED_VERSIONS:
        return f"fairchem-core {installed} is not one of {', '.join(SUPPORTED_VERSIONS)}"
    source = textwrap.dedent(inspect.getsource(mole_class.forward))
    if hashlib.sha256(source.encode()).hexdigest() != FORWARD_SHA256:
        return f"MOLE.forward in fairchem-core {installed} is not the audited source"
    return None


def split_mole_layers(module) -> int:
    """Bind :func:`_split_forward` to every upstream ``MOLE`` under ``module``.

    Returns the number of layers changed. A model without MOLE layers (eSEN,
    a merged UMA) is left alone silently; with an unaudited fairchem the
    layers keep the upstream method and a warning says so. Subclasses of
    ``MOLE`` are never touched.
    """
    try:
        from fairchem.core.models.uma.nn.mole import MOLE
    except ImportError:
        return 0
    layers = [
        layer for layer in module.modules()
        if type(layer) is MOLE and not getattr(layer, "_kit_split_mole", False)
    ]
    if not layers:
        return 0
    reason = _unsupported_reason(MOLE)
    if reason is not None:
        warnings.warn(
            f"UMA batch mode keeps fairchem's per-system MOLE slicing ({reason}); "
            "results are unchanged, but large batches run slower.",
            stacklevel=3,
        )
        return 0
    for layer in layers:
        layer.forward = types.MethodType(_split_forward, layer)
        layer._kit_split_mole = True
    return len(layers)
