from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from dkt.models import KneeTwinConfig, Patient


class PatientRegistry:
    """Lightweight loader for patient metadata and knee twin configs."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = base_dir or Path(__file__).resolve().parents[1] / "data" / "patients"
        self._patients: Dict[str, Patient] = {}
        self._configs: Dict[str, KneeTwinConfig] = {}
        self._load()

    def _load(self) -> None:
        patients_path = self._base_dir / "patients.json"
        configs_path = self._base_dir / "knee_twin_configs.json"
        if patients_path.exists():
            data = json.loads(patients_path.read_text(encoding="utf-8"))
            for entry in data:
                patient = Patient(**entry)
                self._patients[patient.patient_id] = patient
        if configs_path.exists():
            data = json.loads(configs_path.read_text(encoding="utf-8"))
            for entry in data:
                config = KneeTwinConfig(**entry)
                self._configs[config.patient_id] = config

    def list_patients(self) -> List[Patient]:
        return list(self._patients.values())

    def get_patient(self, patient_id: str) -> Optional[Patient]:
        return self._patients.get(patient_id)

    def get_config(self, patient_id: str) -> Optional[KneeTwinConfig]:
        return self._configs.get(patient_id)

    def to_dict(self) -> Dict[str, Dict]:
        return {patient_id: asdict(patient) for patient_id, patient in self._patients.items()}
