"""UMA / fairchem backend guard behavior (no real checkpoints loaded)."""

from __future__ import annotations

import sys
import types

import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from ase_calculator_kit import get_calculator


def _install_fake_fairchem(monkeypatch, seen: dict):
    class FakeFAIRChemCalculator(Calculator):
        implemented_properties = ["energy"]

        def __init__(self, predictor, **kwargs):
            super().__init__()
            seen["predictor"] = predictor
            seen["kwargs"] = kwargs

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            seen["runs"] = seen.get("runs", 0) + 1
            self.results = {"energy": -1.}

    def fake_get_predict_unit(model_name, device=None, **kwargs):
        seen["model"] = model_name
        seen["device"] = device
        seen["predict_unit_kwargs"] = kwargs
        return object()

    pretrained_mlip = types.ModuleType("fairchem.core.pretrained_mlip")
    pretrained_mlip.get_predict_unit = fake_get_predict_unit

    core = types.ModuleType("fairchem.core")
    core.FAIRChemCalculator = FakeFAIRChemCalculator
    core.pretrained_mlip = pretrained_mlip

    fairchem = types.ModuleType("fairchem")
    fairchem.core = core

    # Both supported versions build the settings of 2.24's names with these functions.
    inference = types.ModuleType("fairchem.core.units.mlip_unit.api.inference")
    for name in ("nitro", "multigpu", "high_precision", "batch", "traineval"):
        setattr(inference, f"inference_settings_{name}", lambda name=name: f"settings of {name}")
    inference.UMANitroNotSupportedError = type("UMANitroNotSupportedError", (RuntimeError,), {})
    inference.MergeMoleConsistencyError = type("MergeMoleConsistencyError", (ValueError,), {})

    monkeypatch.setitem(sys.modules, "fairchem", fairchem)
    monkeypatch.setitem(sys.modules, "fairchem.core", core)
    for package in ("units", "units.mlip_unit", "units.mlip_unit.api"):
        monkeypatch.setitem(sys.modules, f"fairchem.core.{package}", types.ModuleType(package))
    sys.modules["fairchem.core.units.mlip_unit.api"].inference = inference
    monkeypatch.setitem(sys.modules, inference.__name__, inference)
    return FakeFAIRChemCalculator


def test_uma_rejects_mps():
    # fairchem-core only supports cpu/cuda, so the kit refuses device="mps"
    # before importing fairchem.
    with pytest.raises(ValueError, match="MPS-validated"):
        get_calculator("uma", device="mps")


def test_default_is_uma_nitro_on_uma_s_1p2p1(monkeypatch):
    """The documented default.

    UMA Nitro runs only `uma-s-1p2p1`. Pinning both strings here means a silent
    revert to an earlier checkpoint or to a non-Nitro preset cannot pass.
    """
    seen: dict = {}
    fake = _install_fake_fairchem(monkeypatch, seen)

    calc = get_calculator("uma", device="cpu")

    assert isinstance(calc, fake)
    assert seen["model"] == "uma-s-1p2p1"
    assert seen["device"] == "cpu"
    assert seen["kwargs"] == {"task_name": "omat"}
    assert seen["predict_unit_kwargs"] == {"inference_settings": "settings of nitro"}


def test_an_earlier_checkpoint_stays_selectable(monkeypatch):
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)

    get_calculator("uma", device="cpu", model="uma-s-1p2", task="oc20")

    assert seen["model"] == "uma-s-1p2"
    assert seen["kwargs"] == {"task_name": "oc20"}


@pytest.mark.parametrize(
    "name", ["nitro", "default", "multigpu", "high-precision", "batch", "traineval"]
)
def test_every_inference_preset_reaches_the_predict_unit(monkeypatch, name):
    """The preset belongs to `get_predict_unit`, not to the ASE calculator.

    It used to be unreachable for exactly that reason: `**kwargs` went to
    `FAIRChemCalculator`, which takes only `predict_unit`, `task_name` and a
    deprecated `seed`, so `inference_settings=` came back as a TypeError.
    """
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)

    get_calculator("uma", device="cpu", inference_settings=name)

    selected = {"default": "nitro", "high-precision": "high_precision"}.get(name, name)
    assert seen["predict_unit_kwargs"] == {"inference_settings": f"settings of {selected}"}
    assert "inference_settings" not in seen["kwargs"]


def test_an_inference_settings_object_passes_through(monkeypatch):
    """Anything the named presets do not cover goes through untouched."""
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)
    settings = object()   # stands in for fairchem's InferenceSettings

    get_calculator("uma", device="cpu", inference_settings=settings)

    assert seen["predict_unit_kwargs"]["inference_settings"] is settings


@pytest.mark.parametrize(
    ("device", "nitro_runs", "expected"),
    [("cuda", True, ["nitro", "batch"]), ("cuda", False, ["nitro", "multigpu", "batch"]),
     ("cpu", False, ["nitro", "batch"])],
)
def test_a_fast_mode_falls_back_when_fairchem_refuses(monkeypatch, device, nitro_runs, expected):
    """fairchem-core 2.27 raises for a GPU without Nitro, the CPU and a new composition."""
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)
    monkeypatch.setattr("ase_calculator_kit.backends.mlip.fairchem.resolve_device", lambda device: device)
    inference = sys.modules["fairchem.core.units.mlip_unit.api.inference"]
    loaded = []

    class Unit:
        def __init__(self, settings):
            self.settings = settings

        def predict(self, composition):
            if composition != "Pt36" and self.settings != "settings of batch":
                raise inference.MergeMoleConsistencyError("another composition\n\nChoose one: ...")
            return composition

    def get_predict_unit(model, device, inference_settings):
        loaded.append(inference_settings.removeprefix("settings of "))
        if inference_settings == "settings of nitro" and not nitro_runs:
            raise inference.UMANitroNotSupportedError("no Nitro here\n\nChoose one: ...")
        return Unit(inference_settings)

    monkeypatch.setattr(sys.modules["fairchem.core"].pretrained_mlip, "get_predict_unit", get_predict_unit)

    with pytest.warns(UserWarning) as caught:
        get_calculator("uma", device=device)
        for composition in ("Pt36", "COPt36", "CO", "Pt36"):
            assert seen["predictor"].predict(composition) == composition

    assert loaded == expected  # each change happens once
    assert len(caught) == len(expected) - 1
    assert seen["predictor"].settings == "settings of batch"


def test_a_misspelled_preset_is_refused_before_the_download(monkeypatch):
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)

    with pytest.raises(
        ValueError,
        match="'nitro', 'default', 'multigpu', 'high-precision', 'batch', 'traineval'",
    ):
        get_calculator("uma", device="cpu", inference_settings="nitor")
    assert "model" not in seen


def test_turbo_is_refused_with_its_replacements(monkeypatch):
    """fairchem-core 2.24 removed `turbo`; the kit names what replaced it."""
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)

    with pytest.raises(ValueError, match="removed in fairchem-core 2.24.*'nitro'.*'multigpu'"):
        get_calculator("uma", device="cpu", inference_settings="turbo")
    assert "model" not in seen


@pytest.mark.parametrize(
    "model,task", [("uma-s-1p2p1-ft-d4rev", "omol"), ("uma-s-1p2p1-ft-r2scan", "omat")]
)
def test_a_fine_tune_gets_its_only_task_by_default(monkeypatch, model, task):
    """Each fine-tune carries one task, so leaving `task` out selects it."""
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)

    get_calculator("uma", device="cpu", model=model)

    assert seen["model"] == model
    assert seen["kwargs"] == {"task_name": task}
    assert seen["predict_unit_kwargs"] == {"inference_settings": "settings of nitro"}
    get_calculator("uma", device="cpu", model=model, task=task)  # explicit is fine
    assert seen["kwargs"] == {"task_name": task}


@pytest.mark.parametrize(
    "model,task", [("uma-s-1p2p1-ft-d4rev", "omat"), ("uma-s-1p2p1-ft-r2scan", "omol")]
)
def test_a_fine_tune_refuses_another_task_before_the_download(monkeypatch, model, task):
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)

    with pytest.raises(ValueError, match="has only the"):
        get_calculator("uma", device="cpu", model=model, task=task)
    assert "model" not in seen


def test_the_d4rev_fine_tune_refuses_d3_before_the_download(monkeypatch):
    """ωB97M-D4rev already contains dispersion; the `omol` row is not the key."""
    from ase_calculator_kit.errors import DispersionError

    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)

    with pytest.raises(DispersionError, match="D4rev"):
        get_calculator("uma", device="cpu", model="uma-s-1p2p1-ft-d4rev", dispersion=True)
    assert "model" not in seen


def test_the_r2scan_fine_tune_keys_d3_on_the_model_not_the_task():
    """`omat` alone would select PBE parameters for an r2SCAN model."""
    from ase_calculator_kit.backends.mlip.fairchem import _resolve_task
    from ase_calculator_kit.dispersion import precheck_dispersion_xc

    task, key = _resolve_task("uma-s-1p2p1-ft-r2scan", "auto")
    assert (task, key) == ("omat", "uma-s-1p2p1-ft-r2scan")
    assert precheck_dispersion_xc("uma", key, dispersion=True, dispersion_xc=None) == "r2scan"
    assert _resolve_task("uma-s-1p2p1", "auto") == ("omat", "omat")


def test_the_d4rev_fine_tune_requires_electronic_state(monkeypatch):
    seen: dict = {}
    _install_fake_fairchem(monkeypatch, seen)
    atoms = Atoms("OH")
    atoms.calc = get_calculator("uma", device="cpu", model="uma-s-1p2p1-ft-d4rev")

    with pytest.raises(ValueError):
        atoms.get_potential_energy()
    atoms.info.update(charge=0, spin=2)
    assert atoms.get_potential_energy() == -1.


def test_esen_is_separate_and_omol_only(monkeypatch):
    from ase_calculator_kit.backends.mlip.esen import ESEN_MODELS
    from ase_calculator_kit.errors import DispersionError

    seen = {}
    _install_fake_fairchem(monkeypatch, seen)
    get_calculator("esen", device="cpu")
    assert seen["model"] == "esen-sm-conserving-all-omol"
    assert seen["kwargs"] == {"task_name": "omol"}
    assert seen["predict_unit_kwargs"] == {"inference_settings": "settings of batch"}
    for model in ESEN_MODELS:
        get_calculator("esen", model=model, device="cpu")
        assert seen["model"] == model
    with pytest.raises(ValueError):
        get_calculator("esen", task="omat")
    with pytest.raises(ValueError):
        get_calculator("esen", model="esen_30m_omat")
    with pytest.raises(DispersionError):
        get_calculator("esen", dispersion=True)


@pytest.mark.parametrize("backend", ["esen", "uma"])
def test_omol_requires_state_before_inference_and_cache(monkeypatch, backend):
    seen = {}
    _install_fake_fairchem(monkeypatch, seen)
    a = Atoms("OH")
    a.calc = get_calculator(backend, task="omol", device="cpu")
    for info in ({}, {"charge": 0}, {"charge": 0, "spin": 1}, {"charge": 0., "spin": 2}):
        a.info = info.copy()
        with pytest.raises(ValueError):
            a.get_potential_energy()
        assert a.info == info and "runs" not in seen
    a.info.update(charge=0, spin=2)
    assert a.get_potential_energy() == -1.
    assert seen["runs"] == 1
    del a.info["spin"]
    with pytest.raises(ValueError, match="requires"):
        a.get_potential_energy()
    assert not a.calc.results
    # Unrelated UMA tasks retain their upstream input contract.
    a.calc = get_calculator("uma", task="omat", device="cpu")
    a.info.clear()
    assert a.get_potential_energy() == -1.


def test_molecular_guard_preserves_ase_name_and_mapped_state():
    from ase_calculator_kit.backends.mlip._molecular_state import molecular_calculator_type

    class Dummy(Calculator):
        implemented_properties = ["energy"]
        info_keys = {"total_charge": "q", "total_spin": "multiplicity"}

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": -1.}

    calc = molecular_calculator_type(Dummy)()
    assert calc.name == Dummy().name
    atoms = Atoms("H2")
    atoms.info.update(q=0, multiplicity=1)
    calc.calculate(atoms)  # keep the optional-argument ASE interface
    assert calc.get_potential_energy(atoms) == -1.
    atoms.info.pop("q")
    with pytest.raises(ValueError, match="requires"):
        calc.get_potential_energy(atoms)


def test_mole_split_overlaps_follow_checkpoint_blocks():
    from ase_calculator_kit.backends.mlip._fairchem_mole import _overlaps

    sizes = [3, 0, 4, 2]  # edges [0,3) [3,3) [3,7) [7,9)
    assert _overlaps(sizes, 0, 9) == ([0, 2, 3], [3, 4, 2])
    assert _overlaps(sizes, 2, 4) == ([0, 2], [1, 3])
    assert _overlaps(sizes, 7, 2) == ([3], [2])
    assert _overlaps(sizes, 9, 0) == ([], [])
