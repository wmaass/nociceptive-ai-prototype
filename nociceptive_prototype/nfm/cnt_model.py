from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

from nociceptive_prototype.dkt.simulator import SimulationResult


@dataclass
class CNTEvent:
    patient_id: Optional[str]
    scenario: str
    cnt: float
    embedding: List[float]
    narrative: str
    context: Dict[str, float]
    stress_summary: Dict[str, float]
    timestamp: str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


class CNTModel:
    """Toy NFM implementation turning mechanical tensors into CNT signals."""

    def __init__(self) -> None:
        self._sensitized_thresholds: Dict[str, float] = {}

    def evaluate(self, simulation: SimulationResult) -> CNTEvent:
        summary = self._summarize(simulation)
        threshold = self._threshold(simulation.scenario)
        raw = self._raw_score(summary)
        cnt = max(0.0, min(1.0, raw - threshold + 0.5))
        embedding = self._embed(summary, cnt)
        narrative = self._narrative(simulation.scenario, summary, cnt)
        self._update_threshold(simulation.scenario, cnt)
        return CNTEvent(
            patient_id=simulation.patient_id or simulation.context.get("patient_id"),
            scenario=simulation.scenario,
            cnt=round(cnt, 3),
            embedding=embedding,
            narrative=narrative,
            context=simulation.context,
            stress_summary=summary,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def _summarize(self, simulation: SimulationResult) -> Dict[str, float]:
        stress_vals = [frame.stress for frame in simulation.frames]
        strain_vals = [frame.strain for frame in simulation.frames]
        shear_vals = [frame.shear for frame in simulation.frames]
        summary = {
            "stress_mean": sum(stress_vals) / len(stress_vals),
            "stress_peak": max(stress_vals),
            "strain_mean": sum(strain_vals) / len(strain_vals),
            "strain_peak": max(strain_vals),
            "shear_mean": sum(shear_vals) / len(shear_vals),
            "shear_peak": max(shear_vals),
        }
        return {k: round(v, 3) for k, v in summary.items()}

    def _raw_score(self, summary: Dict[str, float]) -> float:
        stress_score = 0.45 * summary["stress_peak"] + 0.25 * summary["stress_mean"]
        strain_score = 0.2 * summary["strain_peak"] + 0.05 * summary["strain_mean"]
        shear_score = 0.1 * (summary["shear_peak"] + summary["shear_mean"])
        return stress_score + strain_score + shear_score

    def _threshold(self, scenario: str) -> float:
        return self._sensitized_thresholds.get(scenario, 0.55)

    def _update_threshold(self, scenario: str, cnt: float) -> None:
        # Simple sensitization: intense CNT reduces threshold down to 0.3.
        prev = self._sensitized_thresholds.get(scenario, 0.55)
        delta = -0.04 * (cnt - 0.4)
        new_threshold = max(0.3, min(0.7, prev + delta))
        self._sensitized_thresholds[scenario] = round(new_threshold, 3)

    def _embed(self, summary: Dict[str, float], cnt: float) -> List[float]:
        normalized = [
            summary["stress_mean"],
            summary["stress_peak"],
            summary["strain_mean"],
            summary["strain_peak"],
            summary["shear_mean"],
            summary["shear_peak"],
            cnt,
            round(cnt * summary["stress_peak"], 3),
        ]
        return [round(v, 3) for v in normalized]

    def _narrative(self, scenario: str, summary: Dict[str, float], cnt: float) -> str:
        if cnt < 0.35:
            tone = "Nominal load distribution observed."
        elif cnt < 0.6:
            tone = "Mild nociceptive activation; monitor repeated cycles."
        else:
            tone = "Significant nociceptive pattern detected; recommend load redistribution."
        driver = max(
            ("stress", summary["stress_peak"]),
            ("strain", summary["strain_peak"]),
            ("shear", summary["shear_peak"]),
            key=lambda item: item[1],
        )[0]
        return (
            f"{scenario.replace('_', ' ').title()}: CNT={cnt:.2f}. "
            f"Peak {driver} dominates response (σ={summary['stress_peak']}, "
            f"ε={summary['strain_peak']}, τ={summary['shear_peak']}). {tone}"
        )
