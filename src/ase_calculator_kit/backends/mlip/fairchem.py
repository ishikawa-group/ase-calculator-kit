"""fairchem / UMA backend (https://github.com/facebookresearch/fairchem)."""

from __future__ import annotations

import warnings
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from ase.calculators.calculator import Calculator

from ...device import resolve_device
from ...dispersion import precheck_dispersion_xc, wrap_with_d3
from ...errors import BatchNotSupportedError, MissingDependencyError
from .._batch import load_torchsim
from ..base import BaseBackend
from ._fairchem_mole import split_mole_layers
from ._molecular_state import molecular_calculator_type

if TYPE_CHECKING:  # never imported at runtime - see invariant 3
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

#: fairchem's named inference presets, checked here rather than upstream.
#:
#: Checking the name here means the error arrives before the checkpoint download.
#: The names are fairchem-core 2.24's. 2.27 renamed its modes and gave
#: ``high-precision`` another meaning (Nitro, which has no double backward), so
#: the kit hands over the settings of 2.24's names instead of the name; both
#: versions build them with ``inference_settings_<name>()``.
INFERENCE_SETTINGS = (
    "nitro", "default", "multigpu", "high-precision", "batch", "traineval",
)

#: Removed in fairchem-core 2.24. Refused here with the same advice upstream
#: gives, because the name check above runs before fairchem is imported.
_REMOVED_INFERENCE_SETTINGS = {
    "turbo": (
        "inference_settings='turbo' was removed in fairchem-core 2.24. Use the "
        "default 'nitro' for single-GPU MD, or 'multigpu' (turbo's former "
        "settings) for multi-worker inference."
    ),
}


#: Single-task fine-tunes of uma-s-1p2p1 (fairchem-core 2.24), mapped to the one
#: task each carries. A fine-tune changes the level of theory, so its model name
#: rather than its task keys the D3 policy: ``omat`` on the r2SCAN fine-tune is
#: not ``omat`` on PBE+U, and ``omol`` on the D4rev fine-tune is ωB97M-D4rev.
FINE_TUNED_MODELS = {
    "uma-s-1p2p1-ft-d4rev": "omol",
    "uma-s-1p2p1-ft-r2scan": "omat",
}


class _FallbackPredictor:
    """A predict unit that changes mode when its fast mode refuses a request.

    fairchem-core up to 2.26 did this by itself; 2.27 raises. Where Nitro
    cannot run (the GPU, the checkpoint), the next fastest mode on CUDA is
    ``multigpu``. A model merged for one composition, charge, spin and task
    cannot take another one, so that change leads to ``batch``, as does the
    CPU, where merging and compiling cost more than they save. A change is
    announced and permanent.
    """

    def __init__(self, load, settings, inference, device: str) -> None:
        self._load = load
        self._inference = inference
        self._on_cuda = device.startswith("cuda")
        self._refusals = (
            inference.UMANitroNotSupportedError, inference.MergeMoleConsistencyError,
        )
        try:
            self._unit = load(settings)
        except self._refusals as exc:
            self._fall_back(exc)

    def __getattr__(self, name: str) -> Any:
        if name == "_unit":  # not set yet: do not look it up on itself
            raise AttributeError(name)
        return getattr(self._unit, name)

    def _fall_back(self, exc: Exception) -> None:
        nitro_only = isinstance(exc, self._inference.UMANitroNotSupportedError)
        name = "multigpu" if nitro_only and self._on_cuda else "batch"
        warnings.warn(
            f"{str(exc).splitlines()[0]}. Continuing with inference_settings={name!r}, "
            "which is slower per step.",
            stacklevel=2,
        )
        self._unit = self._load(getattr(self._inference, f"inference_settings_{name}")())

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        for _ in range(2):  # nitro -> multigpu -> batch
            try:
                return self._unit.predict(*args, **kwargs)
            except self._refusals as exc:
                self._fall_back(exc)
        return self._unit.predict(*args, **kwargs)


def _load_predictor(model: str, device: str, inference_settings: Any) -> Any:
    """Build the predict unit for one of the kit's preset names or a settings object."""
    from fairchem.core import pretrained_mlip
    from fairchem.core.units.mlip_unit.api import inference

    def load(settings):
        return pretrained_mlip.get_predict_unit(
            model, device=device, inference_settings=settings
        )

    if not isinstance(inference_settings, str):
        return load(inference_settings)
    name = "nitro" if inference_settings == "default" else inference_settings
    settings = getattr(inference, f"inference_settings_{name.replace('-', '_')}")()
    if name in ("batch", "traineval"):  # these serve any structure
        return load(settings)
    return _FallbackPredictor(load, settings, inference, device)


def _check_torch_sim_pair() -> None:
    """Refuse a fairchem-core and torch-sim that read ``pbc`` differently.

    fairchem-core 2.27 needs the per-system pbc of torch-sim 0.7, older ones
    the single triple of 0.6. pip installs either pair, and upstream then
    stops on an ``AssertionError`` without a message or on a tensor shape.
    """
    try:
        fairchem, torch_sim = version("fairchem-core"), version("torch-sim-atomistic")
    except PackageNotFoundError:  # a source tree without metadata
        return
    new_fairchem = tuple(int(part) for part in fairchem.split(".")[:2]) >= (2, 27)
    new_torch_sim = tuple(int(part) for part in torch_sim.split(".")[:2]) >= (0, 7)
    if new_fairchem != new_torch_sim:
        raise BatchNotSupportedError(
            f"fairchem-core {fairchem} cannot run batches with torch-sim-atomistic "
            f"{torch_sim}: fairchem-core 2.27 and later need torch-sim 0.7, earlier ones "
            "0.6. Update both with: pip install -U 'fairchem-core>=2.27,<3' "
            "'torch-sim-atomistic>=0.7,<0.8'"
        )


class FairChemBackend(BaseBackend):
    name = "uma"

    def create_calculator(
        self,
        *,
        device: str = "auto",
        model: str = "uma-s-1p2p1",
        task: str = "auto",
        inference_settings: str | InferenceSettings = "nitro",
        dispersion: bool = False,
        dispersion_xc: str | None = None,
        dispersion_damping: str | None = None,
        dispersion_cutoff: float | None = None,
        dispersion_cutoff_smoothing: str | None = None,
        **kwargs,
    ) -> Calculator:
        """Create a :class:`fairchem.core.FAIRChemCalculator` for a UMA model.

        UMA checkpoints are gated on Hugging Face. If creation fails with an
        authorization error, request access to the model repository and run
        ``huggingface-cli login``.

        Parameters
        ----------
        device:
            ``"auto"`` (cuda > cpu) or explicit ``"cuda"`` / ``"cpu"``. Apple
            Silicon ``"mps"`` is not supported: fairchem-core's predict unit
            asserts ``device in {"cpu", "cuda"}``, so ``"mps"`` is rejected
            before this wrapper runs.
        model:
            UMA model name. Defaults to ``"uma-s-1p2p1"``, the newest small
            UMA checkpoint and the one UMA Nitro is built for. It entered
            fairchem-core's model registry in 2.22.0 and Nitro arrived in
            2.24.0, which is why the ``uma`` extra requires
            ``fairchem-core>=2.24``. The earlier checkpoints stay selectable by
            name: ``"uma-s-1p2"``, ``"uma-s-1p1"``, ``"uma-m-1p1"``; they run
            without Nitro (fairchem warns and uses ``multigpu``). Anything
            not in the registry is rejected by fairchem itself; this package
            adds no aliases, so one checkpoint has exactly one name.

            Two single-task fine-tunes of ``uma-s-1p2p1`` (fairchem-core 2.24)
            move the level of theory, and both run on UMA Nitro:

            ========================= ======== ===============================
            ``model``                 ``task`` Level of theory
            ========================= ======== ===============================
            ``uma-s-1p2p1-ft-d4rev``  ``omol`` ωB97M-D4rev, dispersion included
            ``uma-s-1p2p1-ft-r2scan`` ``omat`` r²SCAN, no dispersion, not
                                               spin-polarized
            ========================= ======== ===============================

            ``ft-d4rev`` was fine-tuned on about 4M OMol25 structures relabelled
            at ωB97M-D4rev: molecules, noncovalent interactions, molecular
            liquids and crystals. Charge and multiplicity work as for the
            ``omol`` task, and ``dispersion=True`` is refused. ``ft-r2scan`` was
            trained on MAD-1.6 (arXiv:2603.02089) and treats every system as
            non-magnetic: do not use it for magnetic systems or for cohesive
            energies (isolated atoms are often magnetic) — use ``uma-s-1p2p1``
            with ``omat`` there. ``dispersion=True`` adds D3(BJ) with r²SCAN
            parameters, as fairchem recommends. Both were trained on less data
            than ``uma-s-1p2p1``, which is often more accurate at its own
            levels of theory, and neither ships isolated-atom reference
            energies, so single-atom energies may be unreliable.
        task:
            The ``task_name`` selecting the domain-specific head. ``"auto"``
            (the default) means ``"omat"`` for the multi-task checkpoints and
            the one task a fine-tune carries; any other task on a fine-tune is
            a ``ValueError`` before the download. A single UMA model serves
            many domains; pick the task matching your system:

            ======= ==================================================
            ``task`` Use for
            ======= ==================================================
            ``omat`` Inorganic bulk/materials, stress, cell optimization
            ``omol`` Molecules and polymers
            ``oc20`` Catalyst surfaces and adsorption
            ``oc22`` Oxide catalysis
            ``oc25`` Electrochemistry / solid-liquid interfaces
            ``odac`` MOFs and direct air capture
            ``omc``  Molecular crystals
            ======= ==================================================

            For the molecular task (``omol``), set ``atoms.info["charge"]`` (total
            charge) and ``atoms.info["spin"]`` (spin multiplicity, ``2S+1``)
            *before* computing::

                atoms.info["charge"] = -1
                atoms.info["spin"] = 2
                atoms.calc = get_calculator("uma", task="omol")

            For ``omol``, the kit rejects missing/noninteger charge or
            multiplicity and inconsistent electron counts before inference or
            cached results. Upstream's neutral-singlet fallback is not used.
            Other tasks keep their existing input contract.
        inference_settings:
            How the predict unit is built, which is where UMA's speed/precision
            trade lives. One of the names below, or a ``fairchem.core``
            ``InferenceSettings`` object for anything they do not cover
            (``max_atoms``, ``edge_chunk_size``, ``execution_mode`` ...).

            ================== ==== ====================== ==================
            name               CUDA Model                  Use for
            ================== ==== ====================== ==================
            ``nitro``          TF32 UMA Nitro kernels      MD and relaxation
            ``default``        TF32 alias of ``nitro``     (same as ``nitro``)
            ``multigpu``       TF32 merge_mole + compile   ``workers > 1``
            ``high-precision`` FP32 merge_mole + compile   model comparisons
            ``batch``          FP32 unmerged               varying structures
            ``traineval``      FP32 unmerged, graph v1     training numbers
            ================== ==== ====================== ==================

            **The default is UMA Nitro** (since 0.6.3, fairchem-core 2.24):
            a standalone ``uma-s-1p2p1`` model with fused Triton/CuTe kernels
            and CUDA graphs, for one system per call on a CUDA GPU of compute
            capability 8.x or newer. fairchem-core 2.27 lists the GPUs it runs
            on: whole H100, A100, H200, GB200 and GB300, not MIG slices. Where
            Nitro cannot run (the GPU, another checkpoint), the kit warns and
            uses ``multigpu``; on the CPU, and after a change of composition,
            task, charge or spin, ``batch``. The call still succeeds. fairchem
            did this itself up to 2.26; 2.27 raises, also for an
            ``InferenceSettings`` object, which is passed on as it is. ``turbo`` was
            removed upstream in 2.24 and is refused here with that advice.

            **Nitro and multigpu compute in TF32 on CUDA.** That is reduced
            precision, and fairchem logs ``Running in a reduced-precision
            mode`` when it applies. Use ``"high-precision"`` (merge_mole +
            compile in FP32) when the number is going into a comparison
            between models, and for Hessians: Nitro has no double backward.
            fairchem scopes TF32 to its own forward pass and restores
            ``torch.get_float32_matmul_precision()`` afterwards, so it does not
            leak into other calculators in the same process. TF32 does not
            apply on the CPU.

            **The fast paths assume a fixed system.** Composition, task, total
            charge and spin must all stay constant, which MD satisfies and a
            loop over different structures does not. The kit then falls back
            with a warning, but paying for a Nitro build or a merge and a
            compile before discarding them is waste: use ``"batch"`` when the
            structures vary.
        dispersion, dispersion_xc:
            Add a Grimme-D3(BJ) correction. The D3 ``xc`` depends on the task's
            DFT level (e.g. ``omat``→pbe, ``oc20``→rpbe), and for a fine-tune on
            the model's (``ft-r2scan``→r2scan; ``ft-d4rev`` is rejected). Rejected for the tasks
            whose reference data already accounts for dispersion: ``oc25``
            (RPBE+D3 with zero damping), ``omol`` (ωB97M-V nonlocal),
            ``odac`` (PBE-D3) and ``omc``
            (PBE+D3). See ``docs/models.md``.
        dispersion_damping:
            ``"bj"`` (Becke-Johnson, the default) or ``"zero"``. The two are
            separately fitted parameter sets. On molecule-metal systems the
            choice is not cosmetic: D3 does not screen a metal's C6
            coefficients, so for RPBE the two dampings differ by roughly a
            factor of two. Match the reference dataset when there is one --
            OC25, for example, is RPBE + D3 with zero damping.
        dispersion_cutoff, dispersion_cutoff_smoothing:
            The D3 term's numerical settings. They default to PFP's 14 Å
            and ``"poly"``, not torch-dftd's own 50.3 Å and ``"none"``,
            so that the correction added here is the same quantity PFP
            adds. See ``ase_calculator_kit.dispersion.DEFAULT_CUTOFF``.
        """
        if isinstance(inference_settings, str) and (
            inference_settings in _REMOVED_INFERENCE_SETTINGS
        ):
            raise ValueError(_REMOVED_INFERENCE_SETTINGS[inference_settings])
        if isinstance(inference_settings, str) and (
            inference_settings not in INFERENCE_SETTINGS
        ):
            valid = ", ".join(repr(name) for name in INFERENCE_SETTINGS)
            raise ValueError(
                f"Unknown inference_settings {inference_settings!r}. "
                f"Supported: {valid}, or an InferenceSettings object."
            )
        task, policy_key = _resolve_task(model, task)
        # Validate the dispersion policy before loading the model (fail fast).
        d3_xc = precheck_dispersion_xc(
            self.name, policy_key, dispersion=dispersion, dispersion_xc=dispersion_xc,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )
        resolved_device = resolve_device(device)

        try:
            from fairchem.core import FAIRChemCalculator
        except ImportError as exc:  # pragma: no cover - exercised via tests with mocks
            raise MissingDependencyError("fairchem-core") from exc

        predictor = _load_predictor(model, resolved_device, inference_settings)
        calculator_type = molecular_calculator_type(FAIRChemCalculator) if task == "omol" else (
            FAIRChemCalculator
        )
        bare = calculator_type(predictor, task_name=task, **kwargs)

        if d3_xc is not None:
            return wrap_with_d3(
                bare, xc=d3_xc, device=resolved_device,
                damping=dispersion_damping,
                cutoff=dispersion_cutoff,
                cutoff_smoothing=dispersion_cutoff_smoothing,
            )
        return bare


    def create_batch_model(
        self,
        *,
        device: str = "auto",
        model: str = "uma-s-1p2p1",
        task: str = "auto",
        dispersion: bool = False,
        dispersion_xc: str | None = None,
        dispersion_damping: str | None = None,
        dispersion_cutoff: float | None = None,
        dispersion_cutoff_smoothing: str | None = None,
        compute_stress: bool | None = None,
        **kwargs,
    ) -> Any:
        """Create fairchem's torch-sim ``FairChemModel`` for batched runs.

        Model, task and D3 are selected and checked exactly as in
        :meth:`create_calculator`. Two things differ by construction:

        - **Precision.** fairchem's torch-sim interface always builds the
          ``"batch"`` preset (FP32, unmerged), the one meant for varying
          structures; Nitro and ``multigpu`` assume one fixed system and do
          not apply. ``inference_settings=`` is therefore refused rather than
          ignored. Compare batch numbers with
          ``get_calculator(..., inference_settings="batch")``, not with the
          TF32 Nitro default.
        - **Stress.** Computed by default except for ``omol``, where it has
          no meaning; ``compute_stress=`` overrides.

        UMA's MOLE layers get the kit's per-system ``torch.split`` (see
        ``_fairchem_mole``): same weights and arithmetic, without the
        per-slice backward that made large batches slower per structure.
        It applies to the audited fairchem-core version only; any other keeps
        upstream's method and warns.

        For ``omol`` (and the ``ft-d4rev`` fine-tune) every structure needs
        integer ``atoms.info["charge"]`` and ``atoms.info["spin"]``
        (multiplicity). The batch helpers read them; a torch-sim state built
        without them is refused instead of being computed as neutral.
        """
        if "inference_settings" in kwargs:
            raise ValueError(
                "Batch mode always uses fairchem's 'batch' inference preset "
                "(FP32, unmerged model): fairchem's torch-sim interface fixes "
                "it, and Nitro/multigpu assume a single fixed system. Remove "
                "inference_settings=."
            )
        task, policy_key = _resolve_task(model, task)
        d3_xc = precheck_dispersion_xc(
            self.name, policy_key, dispersion=dispersion, dispersion_xc=dispersion_xc,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
        )
        resolved_device = resolve_device(device)
        torchsim = load_torchsim()
        try:
            from fairchem.core.calculate.torchsim_interface import FairChemModel
        except ImportError as exc:  # pragma: no cover - exercised via tests with mocks
            raise MissingDependencyError("fairchem-core") from exc
        import torch

        molecular = task == "omol"
        stress = (not molecular) if compute_stress is None else bool(compute_stress)
        _check_torch_sim_pair()
        base = FairChemModel(
            model,
            device=torch.device(resolved_device),
            task_name=task,
            compute_stress=stress,
            **kwargs,
        )
        # Instance-local, version- and source-guarded (see _fairchem_mole).
        split_mole_layers(getattr(getattr(base, "predictor", None), "model", base))
        return torchsim.wrap_batch_model(
            base,
            settings={
                "backend": self.name,
                "model": model,
                "task": task,
                "inference_settings": "batch",
            },
            d3_xc=d3_xc,
            device=resolved_device,
            dispersion_damping=dispersion_damping,
            dispersion_cutoff=dispersion_cutoff,
            dispersion_cutoff_smoothing=dispersion_cutoff_smoothing,
            requires_charge_spin=molecular,
            extras={"charge": "charge", "spin": "spin"} if molecular else None,
        )


def _resolve_task(model: str, task: str) -> tuple[str, str]:
    """Return ``(task, dispersion policy key)`` for a UMA checkpoint.

    A fine-tune carries exactly one task, so ``"auto"`` resolves to it and any
    other task is refused before the download. Its model name keys the D3
    policy, because the fine-tune's level of theory is not its task's.
    """
    fine_tune_task = FINE_TUNED_MODELS.get(model)
    if fine_tune_task is None:
        task = "omat" if task == "auto" else task
        return task, task
    if task not in ("auto", fine_tune_task):
        raise ValueError(
            f"{model} has only the {fine_tune_task!r} task; got task={task!r}. "
            "Omit task, or use uma-s-1p2p1 for the other tasks."
        )
    return fine_tune_task, model
