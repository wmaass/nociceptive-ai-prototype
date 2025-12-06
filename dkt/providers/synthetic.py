from __future__ import annotations

import math
import random
from typing import List

from dkt.config import ScenarioConfig
from dkt.models import StressFrame
from dkt.providers.base import ProviderOutput, SimulationProvider


class SyntheticProvider(SimulationProvider):
    """Default provider using analytic waveforms."""

    def __init__(self, *, seed: int | None = None) -> None:
        self._default_seed = seed

    def generate(
        self,
        config: ScenarioConfig,
        *,
        steps: int,
        duration_s: float,
        seed: int | None = None,
        patient_id: str | None = None,
    ) -> ProviderOutput:
        rng = random.Random(seed if seed is not None else self._default_seed)
        frames: List[StressFrame] = []
        for idx in range(steps):
            t = (idx / (steps - 1)) * duration_s if steps > 1 else 0.0
            harmonic = math.sin((2 * math.pi * t) / duration_s) if duration_s else 0.0
            noise = rng.uniform(-0.04, 0.04)
            stress = config.stress_base + config.stress_gain * harmonic + noise
            strain = config.strain_base + config.strain_gain * abs(harmonic) + noise * 0.5
            shear = config.shear_base + config.shear_gain * harmonic * 0.6 + noise * 0.4
            frames.append(
                StressFrame(
                    time=round(t, 4),
                    stress=max(stress, 0.0),
                    strain=max(strain, 0.0),
                    shear=max(shear, 0.0),
                )
            )
        return ProviderOutput(
            frames=frames,
            context={"provider": "synthetic"},
        )
