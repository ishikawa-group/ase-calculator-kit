"""The instance-local MOLE split for UMA batch mode, without fairchem.

``MOLE`` below re-implements fairchem-core 2.24.0's ``MOLE.forward`` loop
(per-system ``x[start:end]`` over interval intersections, activation-checkpoint
offset included) so the split can be compared with it on the CPU, values and
input gradients both. The GPU validation compares the real layers.
"""

from __future__ import annotations

import hashlib
import inspect
import sys
import textwrap
import types
import warnings

import pytest

from ase_calculator_kit.backends.mlip import _fairchem_mole


torch = pytest.importorskip("torch")


def _linear_with_folded_batch(x, weight, bias=None):
    should_fold = x.ndim > 2 and torch.is_grad_enabled() and x.requires_grad and not weight.requires_grad
    shape = x.shape
    out = torch.nn.functional.linear(x.flatten(0, -2) if should_fold else x, weight, bias)
    return out.reshape(*shape[:-1], out.shape[-1]) if should_fold else out


class _Globals:
    def __init__(self, coefficients, sizes):
        self.expert_mixing_coefficients = coefficients
        self.mole_sizes = sizes
        self.ac_start_idx = 0


class MOLE(torch.nn.Module):
    def __init__(self, experts, inp, out, tensors):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.weights = torch.nn.Parameter(
            torch.randn(experts, out, inp, generator=generator, dtype=torch.float64),
            requires_grad=False,
        )
        self.bias = torch.nn.Parameter(
            torch.randn(out, generator=generator, dtype=torch.float64), requires_grad=False
        )
        self.global_mole_tensors = tensors

    def forward(self, x):
        weights = torch.einsum(
            "eoi, be->boi", self.weights, self.global_mole_tensors.expert_mixing_coefficients
        )
        offset = self.global_mole_tensors.ac_start_idx
        starts = [0] + torch.cumsum(self.global_mole_tensors.mole_sizes, dim=0).tolist()
        segment = (offset, offset + x.shape[0])
        out = []
        for n, (a, b) in enumerate(zip(starts, starts[1:])):
            lo, hi = max(segment[0], a), min(segment[1], b)
            if lo <= hi:
                out.append(_linear_with_folded_batch(x[lo - offset:hi - offset], weights[n], bias=self.bias))
        return torch.concatenate(out, dim=0)


@pytest.fixture
def fake_fairchem(monkeypatch):
    names = [
        "fairchem", "fairchem.core", "fairchem.core.models", "fairchem.core.models.uma",
        "fairchem.core.models.uma.nn",
    ]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    matmul = types.ModuleType("fairchem.core.models.uma.nn.matmul")
    matmul.linear_with_folded_batch = _linear_with_folded_batch
    mole = types.ModuleType("fairchem.core.models.uma.nn.mole")
    mole.MOLE = MOLE
    monkeypatch.setitem(sys.modules, matmul.__name__, matmul)
    monkeypatch.setitem(sys.modules, mole.__name__, mole)
    source = textwrap.dedent(inspect.getsource(MOLE.forward))
    monkeypatch.setattr(_fairchem_mole, "FORWARD_SHA256", hashlib.sha256(source.encode()).hexdigest())
    monkeypatch.setattr(_fairchem_mole, "version", lambda name: _fairchem_mole.SUPPORTED_VERSIONS[0])
    return mole


def _layers():
    sizes = torch.tensor([5, 0, 7, 3, 6], dtype=torch.int32)
    coefficients = torch.rand(len(sizes), 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    tensors = _Globals(coefficients, sizes)
    return MOLE(4, 6, 5, tensors), MOLE(4, 6, 5, tensors), tensors


@pytest.mark.parametrize("blocks", [None, [8, 8, 5], [4, 13, 4]])
def test_split_matches_upstream_values_and_gradients(fake_fairchem, monkeypatch, blocks):
    upstream, patched, tensors = _layers()
    patched.weights.data.copy_(upstream.weights.data)
    patched.bias.data.copy_(upstream.bias.data)
    container = torch.nn.Sequential(patched)
    assert _fairchem_mole.split_mole_layers(container) == 1
    fallbacks = []
    original = MOLE.forward
    monkeypatch.setattr(
        MOLE, "forward",
        lambda self, x: (fallbacks.append(1) if self is patched else None) or original(self, x),
    )
    assert "forward" not in vars(upstream)  # the other instance is untouched

    total = int(tensors.mole_sizes.sum())
    x = torch.randn(total, 3, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    upstream_x = x.clone().requires_grad_(True)
    patched_x = x.clone().requires_grad_(True)
    cotangent = torch.randn(total, 3, 5, generator=torch.Generator().manual_seed(3), dtype=torch.float64)

    def run(layer, inputs):
        if blocks is None:
            tensors.ac_start_idx = 0
            return layer(inputs)
        out, start = [], 0
        for piece in torch.split(inputs, blocks):
            tensors.ac_start_idx = start
            out.append(layer(piece))
            start += piece.shape[0]
        return torch.concatenate(out)

    want = run(upstream, upstream_x)
    got = run(patched, patched_x)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
    (want * cotangent).sum().backward()
    (got * cotangent).sum().backward()
    torch.testing.assert_close(patched_x.grad, upstream_x.grad, rtol=0, atol=1e-12)
    assert fallbacks == []  # every block went through the split


def test_patch_is_applied_once_and_never_to_subclasses(fake_fairchem):
    layer, _, tensors = _layers()

    class Derived(MOLE):
        pass

    derived = Derived(4, 6, 5, tensors)
    container = torch.nn.Sequential(layer, derived)
    assert _fairchem_mole.split_mole_layers(container) == 1
    assert _fairchem_mole.split_mole_layers(container) == 0
    assert "forward" not in vars(derived)


def test_unaudited_fairchem_keeps_upstream_with_a_warning(fake_fairchem, monkeypatch):
    layer, _, _ = _layers()
    monkeypatch.setattr(_fairchem_mole, "version", lambda name: "2.25.0")
    with pytest.warns(UserWarning, match="2.25.0"):
        assert _fairchem_mole.split_mole_layers(torch.nn.Sequential(layer)) == 0
    assert "forward" not in vars(layer)

    monkeypatch.setattr(_fairchem_mole, "version", lambda name: _fairchem_mole.SUPPORTED_VERSIONS[0])
    monkeypatch.setattr(_fairchem_mole, "FORWARD_SHA256", "0" * 64)
    with pytest.warns(UserWarning, match="not the audited source"):
        assert _fairchem_mole.split_mole_layers(torch.nn.Sequential(layer)) == 0


def test_models_without_mole_layers_are_left_alone_silently(fake_fairchem, monkeypatch):
    monkeypatch.setattr(_fairchem_mole, "version", lambda name: "9.9.9")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _fairchem_mole.split_mole_layers(torch.nn.Linear(2, 2)) == 0


def test_inputs_the_sizes_do_not_cover_go_to_upstream(fake_fairchem, monkeypatch):
    layer, _, tensors = _layers()
    _fairchem_mole.split_mole_layers(torch.nn.Sequential(layer))
    seen = []
    original = MOLE.forward
    monkeypatch.setattr(MOLE, "forward", lambda self, x: seen.append(x.shape[0]) or original(self, x))
    total = int(tensors.mole_sizes.sum())
    layer(torch.randn(total, 6, dtype=torch.float64))
    assert seen == []
    layer(torch.randn(total + 2, 6, dtype=torch.float64))
    assert seen == [total + 2]
