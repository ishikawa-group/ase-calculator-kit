"""get_batch_calculator selection and validation, without torch or torch-sim.

The batch path reuses each backend's selection checks; these tests pin that
every refusal happens before anything heavy is imported or loaded, and that
the resolved choices reach the upstream torch-sim model. ``load_torchsim`` is
replaced by a recorder, so nothing here needs torch.
"""

from __future__ import annotations

import sys
import types

import pytest

from ase_calculator_kit import BatchNotSupportedError, get_batch_calculator, get_calculator
from ase_calculator_kit.errors import DispersionError, MissingDependencyError


class _Recorder:
    """Stands in for ase_calculator_kit._torchsim."""

    def __init__(self):
        self.calls: list[dict] = []

    def wrap_batch_model(self, base, **kwargs):
        self.calls.append({"base": base, **kwargs})
        return {"base": base, **kwargs}


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    for module in ("sevennet", "fairchem", "mattersim", "nequip", "mace", "orb"):
        monkeypatch.setattr(
            f"ase_calculator_kit.backends.mlip.{module}.load_torchsim", lambda: rec
        )
    return rec


def _fake_sevenn_torchsim(monkeypatch, seen: dict, *, fused: bool = False):
    class IrrepsScatterGatterFusedConvolution:
        pass

    class FakeNetwork:
        def modules(self):
            yield self
            if fused:
                yield IrrepsScatterGatterFusedConvolution()

    class FakeSevenNetModel:
        def __init__(self, model, **kwargs):
            seen["model"] = model
            seen["kwargs"] = kwargs
            self.model = FakeNetwork()

    sevenn = types.ModuleType("sevenn")
    torchsim = types.ModuleType("sevenn.torchsim")
    torchsim.SevenNetModel = FakeSevenNetModel
    monkeypatch.setitem(sys.modules, "sevenn", sevenn)
    monkeypatch.setitem(sys.modules, "sevenn.torchsim", torchsim)
    return FakeSevenNetModel


def test_unknown_name_lists_the_choices():
    with pytest.raises(ValueError, match="Available calculators"):
        get_batch_calculator("not-a-model")


@pytest.mark.parametrize("name", ["vasp", "qe", "cp2k", "pyscf", "gpu4pyscf"])
def test_dft_backends_have_no_batch_mode(name):
    with pytest.raises(BatchNotSupportedError, match="DFT backends"):
        get_batch_calculator(name, config={})


@pytest.mark.parametrize("name", ["chgnet", "tensornet", "matgl-chgnet"])
def test_backends_without_a_torchsim_interface_say_so(name):
    with pytest.raises(BatchNotSupportedError, match="no torch-sim interface"):
        get_batch_calculator(name)


def test_batch_not_supported_is_a_kit_error():
    from ase_calculator_kit import CalculatorKitError

    with pytest.raises(CalculatorKitError):
        get_batch_calculator("chgnet")
    with pytest.raises(NotImplementedError):
        get_batch_calculator("chgnet")


def test_missing_torchsim_names_the_batch_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_sim", None)
    monkeypatch.delitem(sys.modules, "ase_calculator_kit._torchsim", raising=False)
    with pytest.raises(MissingDependencyError, match=r"ase-calculator-kit\[batch\]"):
        get_batch_calculator("sevennet", device="cpu", enable_flash=False)


def test_dispersion_policy_is_checked_before_torchsim(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_sim", None)
    monkeypatch.delitem(sys.modules, "ase_calculator_kit._torchsim", raising=False)
    with pytest.raises(DispersionError):
        get_batch_calculator("sevennet", modal="omol25_low", dispersion=True, device="cpu")


def test_sevennet_batch_resolves_modal_and_d3(monkeypatch, recorder):
    seen: dict = {}
    _fake_sevenn_torchsim(monkeypatch, seen)

    result = get_batch_calculator("sevennet", device="cpu", dispersion=True)

    assert seen["model"] == "7net-omni"
    assert seen["kwargs"]["modal"] == "mpa"
    assert seen["kwargs"]["enable_flash"] is False  # auto on CPU
    assert result["d3_xc"] == "pbe"
    assert result["settings"]["modal"] == "mpa"
    assert not result.get("requires_charge_spin", False)


def test_sevennet_batch_single_fidelity_gets_no_modal(monkeypatch, recorder):
    seen: dict = {}
    _fake_sevenn_torchsim(monkeypatch, seen)

    get_batch_calculator("sevennet", model="7net-omat", device="cpu")

    assert seen["kwargs"]["modal"] is None


def test_sevennet_batch_refuses_mps_until_measured(monkeypatch, recorder):
    seen: dict = {}
    _fake_sevenn_torchsim(monkeypatch, seen)
    with pytest.raises(ValueError, match="mps"):
        get_batch_calculator("sevennet", device="mps")
    assert seen == {}


def test_sevennet_batch_uses_flash_automatically_on_cuda(monkeypatch, recorder):
    seen: dict = {}
    _fake_sevenn_torchsim(monkeypatch, seen, fused=True)
    monkeypatch.setitem(sys.modules, "flashTP_e3nn", types.ModuleType("flashTP_e3nn"))

    result = get_batch_calculator("sevennet", device="cuda", modal="matpes_pbe")

    assert seen["kwargs"]["enable_flash"] is True
    assert result["settings"]["enable_flash"] is True


def test_uma_batch_refuses_inference_settings(monkeypatch, recorder):
    with pytest.raises(ValueError, match="'batch' inference preset"):
        get_batch_calculator("uma", device="cpu", inference_settings="nitro")


def _fake_fairchem_torchsim(monkeypatch, seen: dict):
    class FakeFairChemModel:
        def __init__(self, model, **kwargs):
            seen["model"] = model
            seen["kwargs"] = kwargs

    torch = types.ModuleType("torch")
    torch.device = lambda name: f"device:{name}"
    fairchem = types.ModuleType("fairchem")
    core = types.ModuleType("fairchem.core")
    calculate = types.ModuleType("fairchem.core.calculate")
    interface = types.ModuleType("fairchem.core.calculate.torchsim_interface")
    interface.FairChemModel = FakeFairChemModel
    for name, module in {
        "torch": torch,
        "fairchem": fairchem,
        "fairchem.core": core,
        "fairchem.core.calculate": calculate,
        "fairchem.core.calculate.torchsim_interface": interface,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_uma_batch_materials_task_computes_stress(monkeypatch, recorder):
    seen: dict = {}
    _fake_fairchem_torchsim(monkeypatch, seen)

    result = get_batch_calculator("uma", device="cpu", dispersion=True)

    assert seen["model"] == "uma-s-1p2p1"
    assert seen["kwargs"]["task_name"] == "omat"
    assert seen["kwargs"]["compute_stress"] is True
    assert result["requires_charge_spin"] is False
    assert result["d3_xc"] == "pbe"


@pytest.mark.parametrize(
    ("fairchem", "torch_sim", "works"),
    [("2.24.0", "0.6.2", True), ("2.27.0", "0.7.0", True), ("2.26.0", "0.7.0", False), ("2.27.0", "0.6.2", False)],
)
def test_uma_batch_refuses_a_torch_sim_it_cannot_read(monkeypatch, recorder, fairchem, torch_sim, works):
    _fake_fairchem_torchsim(monkeypatch, {})
    installed = {"fairchem-core": fairchem, "torch-sim-atomistic": torch_sim}
    monkeypatch.setattr("ase_calculator_kit.backends.mlip.fairchem.version", installed.__getitem__)

    if works:
        get_batch_calculator("uma", device="cpu")
    else:
        with pytest.raises(BatchNotSupportedError, match="need torch-sim 0.7, earlier ones 0.6"):
            get_batch_calculator("uma", device="cpu")


def test_uma_batch_omol_requires_charge_and_spin(monkeypatch, recorder):
    seen: dict = {}
    _fake_fairchem_torchsim(monkeypatch, seen)

    result = get_batch_calculator("uma", device="cpu", task="omol")

    assert seen["kwargs"]["compute_stress"] is False
    assert result["requires_charge_spin"] is True
    assert result["extras"] == {"charge": "charge", "spin": "spin"}


def test_uma_batch_fine_tune_keys_d3_by_model(monkeypatch, recorder):
    seen: dict = {}
    _fake_fairchem_torchsim(monkeypatch, seen)

    result = get_batch_calculator(
        "uma", model="uma-s-1p2p1-ft-r2scan", device="cpu", dispersion=True
    )

    assert seen["kwargs"]["task_name"] == "omat"
    assert result["d3_xc"] == "r2scan"


def test_esen_batch_is_molecular(monkeypatch, recorder):
    seen: dict = {}
    _fake_fairchem_torchsim(monkeypatch, seen)

    result = get_batch_calculator("esen", device="cpu")

    assert seen["model"] == "esen-sm-conserving-all-omol"
    assert result["requires_charge_spin"] is True
    with pytest.raises(ValueError, match="only task='omol'"):
        get_batch_calculator("esen", device="cpu", task="omat")


def test_mace_batch_accelerator_is_explicit(recorder):
    with pytest.raises(ValueError, match="'none', 'cueq' or 'oeq'"):
        get_batch_calculator("mace", device="cpu", accelerator="auto")


def test_orb_batch_refuses_d3_before_loading(recorder):
    with pytest.raises(DispersionError):
        get_batch_calculator("orb", device="cpu", dispersion=True)


def test_mattersim_batch_refuses_structures_without_a_periodic_axis(monkeypatch, recorder):
    """mattersim 1.2.5's torch-sim wrapper returned NaN for a rattled H2O."""

    class FakePotential:
        @classmethod
        def from_checkpoint(cls, **kwargs):
            return cls()

    class FakeWrapper:
        def __init__(self, potential, **kwargs):
            self.potential = potential

    potential = types.ModuleType("mattersim.forcefield.potential")
    potential.Potential = FakePotential
    torchsim = types.ModuleType("mattersim.torchsim")
    torchsim.TorchSimWrapper = FakeWrapper
    for name, module in {
        "mattersim": types.ModuleType("mattersim"),
        "mattersim.forcefield": types.ModuleType("mattersim.forcefield"),
        "mattersim.forcefield.potential": potential,
        "mattersim.torchsim": torchsim,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    result = get_batch_calculator("mattersim", device="cpu")

    assert isinstance(result["base"], FakeWrapper)
    assert "no periodic axis" in result["nonperiodic_error"]
    assert "get_calculator('mattersim')" in result["nonperiodic_error"]


# --- enable_flash="auto" on the ASE path (default since 0.7.0) ---------------


def _fake_ase_sevenn(monkeypatch, seen: dict, *, fused: bool):
    class IrrepsScatterGatterFusedConvolution:
        pass

    class FakeNetwork:
        def modules(self):
            yield self
            if fused:
                yield IrrepsScatterGatterFusedConvolution()

    class FakeSevenNetCalculator:
        implemented_properties = ["energy"]

        def __init__(self, **kwargs):
            seen["kwargs"] = kwargs
            self.model = FakeNetwork()

    sevenn = types.ModuleType("sevenn")
    calculator = types.ModuleType("sevenn.calculator")
    calculator.SevenNetCalculator = FakeSevenNetCalculator
    monkeypatch.setitem(sys.modules, "sevenn", sevenn)
    monkeypatch.setitem(sys.modules, "sevenn.calculator", calculator)


def test_flash_auto_engages_when_installed_on_cuda(monkeypatch, recwarn):
    seen: dict = {}
    _fake_ase_sevenn(monkeypatch, seen, fused=True)
    monkeypatch.setitem(sys.modules, "flashTP_e3nn", types.ModuleType("flashTP_e3nn"))

    get_calculator("sevennet", modal="matpes_pbe", device="cuda")

    assert seen["kwargs"]["enable_flash"] is True
    assert not [w for w in recwarn if "FlashTP" in str(w.message)]


def test_flash_auto_without_flashtp_warns_once_and_uses_e3nn(monkeypatch):
    seen: dict = {}
    _fake_ase_sevenn(monkeypatch, seen, fused=False)
    monkeypatch.setitem(sys.modules, "flashTP_e3nn", None)

    with pytest.warns(UserWarning, match="SNU-ARC/flashTP"):
        get_calculator("sevennet", modal="matpes_pbe", device="cuda")
    assert seen["kwargs"]["enable_flash"] is False


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_flash_auto_is_silent_off_cuda(monkeypatch, recwarn, device):
    seen: dict = {}
    _fake_ase_sevenn(monkeypatch, seen, fused=False)
    monkeypatch.setitem(sys.modules, "flashTP_e3nn", None)

    get_calculator("sevennet", modal="matpes_pbe", device=device)

    assert seen["kwargs"]["enable_flash"] is False
    assert not [w for w in recwarn if "FlashTP" in str(w.message)]


def test_flash_auto_yields_to_cueq(monkeypatch, recwarn):
    seen: dict = {}
    _fake_ase_sevenn(monkeypatch, seen, fused=False)
    monkeypatch.setitem(sys.modules, "flashTP_e3nn", types.ModuleType("flashTP_e3nn"))

    get_calculator("sevennet", modal="matpes_pbe", device="cuda", enable_cueq=True)

    assert seen["kwargs"]["enable_flash"] is False
    assert seen["kwargs"]["enable_cueq"] is True


def test_flash_auto_fallback_inside_sevenn_warns_instead_of_raising(monkeypatch):
    seen: dict = {}
    _fake_ase_sevenn(monkeypatch, seen, fused=False)
    monkeypatch.setitem(sys.modules, "flashTP_e3nn", types.ModuleType("flashTP_e3nn"))

    with pytest.warns(UserWarning, match="fell back to e3nn"):
        get_calculator("sevennet", modal="matpes_pbe", device="cuda")


def test_flash_rejects_unknown_values(monkeypatch):
    seen: dict = {}
    _fake_ase_sevenn(monkeypatch, seen, fused=False)
    with pytest.raises(ValueError, match="'auto', True or False"):
        get_calculator("sevennet", modal="matpes_pbe", device="cuda", enable_flash="yes")
