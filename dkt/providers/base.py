from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Protocol

from dkt.config import ScenarioConfig
from dkt.models import StressFrame


@dataclass
class ProviderOutput:
    frames: List[StressFrame]
    context: Dict[str, float] | None = None


class SimulationProvider(Protocol):
    """Protocol for Digital Knee Twin providers."""

    def generate(
        self,
        config: ScenarioConfig,
        *,
        steps: int,
        duration_s: float,
        seed: int | None = None,
        patient_id: str | None = None,
    ) -> ProviderOutput:
        ...
