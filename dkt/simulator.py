from __future__ import annotations

from typing import Dict, Iterable

from dkt.config import SCENARIOS, ScenarioConfig
from dkt.models import SimulationResult
from dkt.patient_registry import PatientRegistry
from dkt.providers.base import ProviderOutput, SimulationProvider
from dkt.providers.synthetic import SyntheticProvider


class DigitalKneeTwin:
    """Digital Knee Twin orchestrator with pluggable providers."""

    def __init__(
        self,
        *,
        provider: SimulationProvider | None = None,
        seed: int | None = None,
        patient_registry: PatientRegistry | None = None,
    ) -> None:
        self._default_seed = seed
        self._provider = provider or SyntheticProvider(seed=seed)
        self._patient_registry = patient_registry or PatientRegistry()

    def simulate(
        self,
        scenario: str,
        *,
        patient_id: str | None = None,
        steps: int | None = None,
        duration_s: float | None = None,
        seed: int | None = None,
    ) -> SimulationResult:
        config = self._get_config(scenario)
        steps = steps or config.steps
        duration_s = duration_s or config.duration_s
        provider_seed = seed if seed is not None else self._default_seed
        provider_output = self._provider.generate(
            config,
            steps=steps,
            duration_s=duration_s,
            seed=provider_seed,
            patient_id=patient_id,
        )
        context = self._build_context(config, duration_s, provider_output, patient_id)
        return SimulationResult(
            scenario=scenario,
            patient_id=patient_id,
            context=context,
            frames=provider_output.frames,
        )

    @staticmethod
    def available_scenarios() -> Iterable[str]:
        return SCENARIOS.keys()

    def _get_config(self, scenario: str) -> ScenarioConfig:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario}'. Supported: {', '.join(SCENARIOS)}")
        return SCENARIOS[scenario]

    def _build_context(
        self,
        config: ScenarioConfig,
        duration: float,
        output: ProviderOutput,
        patient_id: str | None,
    ) -> Dict[str, float]:
        context = {
            "load_factor": config.load_factor,
            "instability_index": config.instability,
            "duration": duration,
        }
        if output.context:
            context.update(output.context)
        if patient_id and self._patient_registry:
            config_entry = self._patient_registry.get_config(patient_id)
            if config_entry:
                if config_entry.opensim_model_path:
                    context["opensim_model"] = config_entry.opensim_model_path
                if config_entry.febio_model_path:
                    context["febio_model"] = config_entry.febio_model_path
        return context
