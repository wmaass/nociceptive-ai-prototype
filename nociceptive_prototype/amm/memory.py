from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from nociceptive_prototype.nfm.cnt_model import CNTEvent


@dataclass
class NociceptivePrior:
    scenario: str
    mean_cnt: float
    peak_cnt: float
    episodes: int


class EpisodicMemory:
    """Persists CNT events and derives nociceptive priors.
    
    Maintains an in-memory cache of priors for fast access within a session,
    enabling live feedback: each new event immediately updates priors that
    affect the next CNT calculation.
    """

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._data_dir.mkdir(parents=True, exist_ok=True)
        # In-memory cache of priors per patient to enable live updates within session
        self._priors_cache: Dict[Optional[str], List[NociceptivePrior]] = {}

    def append(self, event: CNTEvent) -> None:
        if event.patient_id:
            self._write_event(event, event.patient_id)
        # maintain aggregate/global log for backwards compatibility
        self._write_event(event, None)

    def _write_event(self, event: CNTEvent, patient_id: Optional[str]) -> None:
        path = self._events_path(patient_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(event.to_json() + "\n")

    def recent_events(self, patient_id: Optional[str] = None, limit: int = 5) -> List[Dict]:
        path = self._events_path(patient_id)
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as fh:
            lines = fh.readlines()[-limit:]
        return [json.loads(line) for line in lines]

    def consolidate(self, patient_id: Optional[str] = None) -> List[NociceptivePrior]:
        events = self._load_all_events(patient_id)
        grouped: Dict[str, List[float]] = {}
        for event in events:
            grouped.setdefault(event["scenario"], []).append(event["cnt"])
        priors: List[NociceptivePrior] = []
        for scenario, cnts in grouped.items():
            priors.append(
                NociceptivePrior(
                    scenario=scenario,
                    mean_cnt=round(sum(cnts) / len(cnts), 3),
                    peak_cnt=round(max(cnts), 3),
                    episodes=len(cnts),
                )
            )
        path = self._priors_path(patient_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump([asdict(prior) for prior in priors], fh, indent=2)
        # Update in-memory cache for live session feedback
        self._priors_cache[patient_id] = priors
        return priors

    def load_priors(self, patient_id: Optional[str] = None) -> List[NociceptivePrior]:
        # Check in-memory cache first (live session priors)
        if patient_id in self._priors_cache:
            return self._priors_cache[patient_id]
        
        path = self._priors_path(patient_id)
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        priors = [NociceptivePrior(**item) for item in raw]
        # Cache for future lookups within this session
        self._priors_cache[patient_id] = priors
        return priors

    def _load_all_events(self, patient_id: Optional[str]) -> List[Dict]:
        path = self._events_path(patient_id)
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh]

    def _events_path(self, patient_id: Optional[str]) -> Path:
        subdir = patient_id or "global"
        return self._data_dir / subdir / "cnt_events.jsonl"

    def _priors_path(self, patient_id: Optional[str]) -> Path:
        subdir = patient_id or "global"
        return self._data_dir / subdir / "prior_summary.json"
