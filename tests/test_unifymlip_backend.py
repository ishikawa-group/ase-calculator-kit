"""UnifyMLIP backend construction without UnifyMLIP, torch or model files."""

from __future__ import annotations

import sys
import types

import pytest

from ase_calculator_kit import get_batch_calculator, get_calculator
from ase_calculator_kit.backends.mlip.unifymlip import _policy_key
from ase_calculator_kit.errors import DispersionError, MissingDependencyError


def _install_fake_unifymlip(monkeypatch, seen, *, functional="PBE"):
    class FakePotential:
        def __init__(self):
            self.functional = functional
            self.device = "cpu"

        def calculator(self, skin=0.0):
            seen["skin"] = skin
            return "UNIFYMLIP_CALC"

        def torchsim_model(self, **kwargs):
            seen["torchsim"] = kwargs
            return "UNIFYMLIP_BATCH"

    class FakeAutoPotential:
        @classmethod
        def from_pretrained(cls, model, **kwargs):
            seen["model"] = model
            seen["kwargs"] = kwargs
            return FakePotential()

    unifymlip = types.ModuleType("unifymlip")
    unifymlip.AutoPotential = FakeAutoPotential
    monkeypatch.setitem(sys.modules, "unifymlip", unifymlip)


def _install_fake_d3(monkeypatch, seen):
    class FakeD3:
        def __init__(self, **kwargs):
            seen["d3"] = kwargs

    class FakeSum:
        def __init__(self, calculators):
            self.calculators = calculators

    torch_dftd = types.ModuleType("torch_dftd")
    module = types.ModuleType("torch_dftd.torch_dftd3_calculator")
    module.TorchDFTD3Calculator = FakeD3
    monkeypatch.setitem(sys.modules, "torch_dftd", torch_dftd)
    monkeypatch.setitem(sys.modules, "torch_dftd.torch_dftd3_calculator", module)
    monkeypatch.setattr("ase.calculators.mixing.SumCalculator", FakeSum)


class _Recorder:
    """Stands in for ase_calculator_kit._torchsim."""

    def wrap_batch_model(self, base, **kwargs):
        return {"base": base, **kwargs}


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr("ase_calculator_kit.backends.mlip.unifymlip.load_torchsim", lambda: rec)
    return rec


@pytest.mark.parametrize(
    "functional,key",
    [
        ("PBE", "pbe"),
        ("PBE+U", "pbe+u"),
        ("r2SCAN", "r2scan"),
        ("RPBE", "rpbe"),
        ("HSE06", "hse06"),
        ("PBE+D3(BJ)", "dispersion-included"),
        ("PBE+U+D3", "dispersion-included"),
        ("PBE+D2", "dispersion-included"),
        ("PBE+D4", "dispersion-included"),
        ("PBE+TS", "dispersion-included"),
        ("PBE+TS/HI", "dispersion-included"),
        ("PBE+MBD", "dispersion-included"),
        ("PBE+IVDW=4", "dispersion-included"),
        ("PBE+vdW-DF", "dispersion-included"),
        ("optB88-vdW", "dispersion-included"),
        ("rev-vdW-DF2", "dispersion-included"),
        ("PBE-D3", "dispersion-included"),
        ("wB97M-V", "dispersion-included"),
        (None, "functional-not-recorded"),
    ],
)
def test_policy_key_follows_the_recorded_functional(functional, key):
    assert _policy_key(functional) == key


def test_model_and_options_reach_unifymlip(monkeypatch):
    seen = {}
    _install_fake_unifymlip(monkeypatch, seen)

    calc = get_calculator("unifymlip", model="ft_model", device="cpu", skin=1.0, dtype="float64")

    assert calc == "UNIFYMLIP_CALC"
    assert seen["model"] == "ft_model"
    assert seen["kwargs"] == {"device": "cpu", "dtype": "float64"}
    assert seen["skin"] == 1.0


def test_auto_device_is_left_to_unifymlip(monkeypatch):
    seen = {}
    _install_fake_unifymlip(monkeypatch, seen)

    get_calculator("unifymlip", model="pbe")

    assert seen["kwargs"] == {"device": "auto"}


def test_model_is_required(monkeypatch):
    _install_fake_unifymlip(monkeypatch, {})
    with pytest.raises(TypeError, match="model"):
        get_calculator("unifymlip")


def test_mps_is_refused_until_measured(monkeypatch):
    seen = {}
    _install_fake_unifymlip(monkeypatch, seen)
    with pytest.raises(ValueError, match="MPS-validated"):
        get_calculator("unifymlip", model="pbe", device="mps")
    assert seen == {}


def test_functional_cannot_be_overridden(monkeypatch):
    seen = {}
    _install_fake_unifymlip(monkeypatch, seen)
    with pytest.raises(TypeError, match="dispersion_xc"):
        get_calculator("unifymlip", model="pbe", functional="PBE")
    assert seen == {}


def test_missing_unifymlip_names_the_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "unifymlip", None)
    with pytest.raises(MissingDependencyError, match="ishikawa-group/unifymlip"):
        get_calculator("unifymlip", model="pbe", device="cpu")


@pytest.mark.parametrize(
    "functional,xc", [("PBE", "pbe"), ("PBE+U", "pbe"), ("r2SCAN", "r2scan")]
)
def test_dispersion_uses_the_recorded_functional(monkeypatch, functional, xc):
    seen = {}
    _install_fake_unifymlip(monkeypatch, seen, functional=functional)
    _install_fake_d3(monkeypatch, seen)

    calc = get_calculator("unifymlip", model="ft_model", device="cpu", dispersion=True)

    assert calc.calculators[0] == "UNIFYMLIP_CALC"
    assert seen["d3"]["xc"] == xc
    assert seen["d3"]["device"] == "cpu"
    assert seen["d3"]["damping"] == "bj"
    assert seen["d3"]["cutoff"] == 14.0
    assert seen["d3"]["cutoff_smoothing"] == "poly"
    # UnifyMLIP's own D3 is never switched on: the kit adds the only D3 term.
    assert "dispersion" not in seen["kwargs"]


@pytest.mark.parametrize("functional", ["PBE+D3(BJ)", "optB88-vdW", "PBE+U+D3"])
def test_dispersion_is_refused_for_a_model_trained_with_dispersion(monkeypatch, functional):
    _install_fake_unifymlip(monkeypatch, {}, functional=functional)
    with pytest.raises(DispersionError, match="double-counting"):
        get_calculator("unifymlip", model="ft_model", device="cpu", dispersion=True)
    # An explicit dispersion_xc cannot override an already-dispersive model.
    with pytest.raises(DispersionError, match="double-counting"):
        get_calculator(
            "unifymlip", model="ft_model", device="cpu", dispersion=True, dispersion_xc="pbe"
        )


@pytest.mark.parametrize("functional", ["RPBE", None])
def test_other_functionals_need_an_explicit_xc(monkeypatch, functional):
    seen = {}
    _install_fake_unifymlip(monkeypatch, seen, functional=functional)
    _install_fake_d3(monkeypatch, seen)

    with pytest.raises(DispersionError, match="not verified"):
        get_calculator("unifymlip", model="ft_model", device="cpu", dispersion=True)

    get_calculator(
        "unifymlip", model="ft_model", device="cpu", dispersion=True, dispersion_xc="rpbe"
    )
    assert seen["d3"]["xc"] == "rpbe"


def test_a_model_trained_with_dispersion_still_loads_without_d3(monkeypatch):
    _install_fake_unifymlip(monkeypatch, {}, functional="PBE+D3(BJ)")
    assert get_calculator("unifymlip", model="ft_model", device="cpu") == "UNIFYMLIP_CALC"


def test_batch_model_gets_the_same_selection(monkeypatch, recorder):
    seen = {}
    _install_fake_unifymlip(monkeypatch, seen, functional="r2SCAN")

    result = get_batch_calculator(
        "unifymlip", model="ft_model", device="cpu", compute_stress=False, dispersion=True
    )

    assert result["base"] == "UNIFYMLIP_BATCH"
    assert seen["torchsim"] == {"skin": 0.0, "compute_forces": True, "compute_stress": False}
    assert result["d3_xc"] == "r2scan"
    assert result["device"] == "cpu"
    assert result["settings"] == {
        "backend": "unifymlip",
        "model": "ft_model",
        "functional": "r2SCAN",
    }


def test_batch_dispersion_policy_is_checked_before_torchsim(monkeypatch):
    _install_fake_unifymlip(monkeypatch, {}, functional="PBE+D3(BJ)")
    monkeypatch.setitem(sys.modules, "torch_sim", None)
    monkeypatch.delitem(sys.modules, "ase_calculator_kit._torchsim", raising=False)
    with pytest.raises(DispersionError, match="double-counting"):
        get_batch_calculator("unifymlip", model="ft_model", device="cpu", dispersion=True)


def test_batch_refuses_mps(monkeypatch, recorder):
    seen = {}
    _install_fake_unifymlip(monkeypatch, seen)
    with pytest.raises(ValueError, match="MPS-validated"):
        get_batch_calculator("unifymlip", model="pbe", device="mps")
    assert seen == {}
