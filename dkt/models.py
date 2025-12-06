from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class StressFrame:
    time: float
    stress: float
    strain: float
    shear: float


@dataclass
class Patient:
    patient_id: str
    alias: str
    sex: Optional[str] = None
    age: Optional[int] = None
    notes: Optional[str] = None


@dataclass
class KneeTwinConfig:
    patient_id: str
    opensim_model_path: Optional[str] = None
    febio_model_path: Optional[str] = None
    mri_model_path: Optional[str] = None
    parameters: Dict[str, float] = field(default_factory=dict)


@dataclass
class SimulationResult:
    scenario: str
    patient_id: Optional[str]
    context: Dict[str, float]
    frames: List[StressFrame]
