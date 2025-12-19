from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    stress_base: float
    stress_gain: float
    strain_base: float
    strain_gain: float
    shear_base: float
    shear_gain: float
    load_factor: float
    instability: float
    duration_s: float = 1.6
    steps: int = 80


# Add brick layer scenarios dynamically in simulate_lifetime_pain.py
# They are created on-the-fly based on age and work history

SCENARIOS: Dict[str, ScenarioConfig] = {
    "normal": ScenarioConfig(
        name="normal",
        stress_base=0.34,
        stress_gain=0.23,
        strain_base=0.27,
        strain_gain=0.17,
        shear_base=0.11,
        shear_gain=0.09,
        load_factor=1.0,
        instability=0.08,
    ),
    "acl_deficient": ScenarioConfig(
        name="acl_deficient",
        stress_base=0.45,
        stress_gain=0.36,
        strain_base=0.32,
        strain_gain=0.23,
        shear_base=0.19,
        shear_gain=0.14,
        load_factor=1.28,
        instability=0.41,
    ),
    "meniscus_overload": ScenarioConfig(
        name="meniscus_overload",
        stress_base=0.52,
        stress_gain=0.42,
        strain_base=0.36,
        strain_gain=0.21,
        shear_base=0.25,
        shear_gain=0.2,
        load_factor=1.46,
        instability=0.34,
    ),
}
