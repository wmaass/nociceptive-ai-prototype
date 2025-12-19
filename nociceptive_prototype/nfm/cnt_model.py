from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional
import numpy as np

from nociceptive_prototype.dkt.simulator import SimulationResult

if TYPE_CHECKING:
    from nociceptive_prototype.amm.memory import EpisodicMemory
    from nociceptive_prototype.profiles import PatientProfile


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
    phase: Optional[str] = None  # Phase name (e.g., "SAFE", "ALARM")
    phase_confidence: Optional[float] = None  # Confidence in phase assignment
    predicted_cnt: Optional[float] = None  # Predicted future CNT
    prediction_confidence: Optional[float] = None  # Confidence in prediction

    def to_json(self) -> str:
        """Convert to JSON, handling numpy types."""
        def convert_numpy_types(obj):
            """Recursively convert numpy types to native Python types."""
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        data = asdict(self)
        data = convert_numpy_types(data)
        return json.dumps(data)


class CNTModel:
    """NFM implementation turning mechanical tensors into CNT signals.
    
    Uses episodic memory to incorporate patient-specific historical patterns
    into the CNT calculation via a hybrid approach: base mechanical score +
    historical bias adjustment. Optionally applies patient profiles for
    pain sensitivity customization.
    """

    def __init__(
        self,
        memory: Optional[EpisodicMemory] = None,
        patient_profile: Optional[PatientProfile] = None,
    ) -> None:
        self._sensitized_thresholds: Dict[str, float] = {}
        self._memory = memory
        self._patient_profile = patient_profile

    def evaluate(self, simulation: SimulationResult) -> CNTEvent:
        summary = self._summarize(simulation)
        threshold = self._threshold(simulation.scenario)
        raw = self._raw_score(summary)
        
        # Base CNT from mechanical calculation
        base_cnt = max(0.0, min(1.0, raw - threshold + 0.5))
        
        # Apply historical bias from episodic memory if available
        cnt = self._apply_memory_bias(base_cnt, simulation.patient_id, simulation.scenario)
        
        # Apply patient-specific profile offset if configured
        if self._patient_profile:
            cnt = cnt + self._patient_profile.cnt_offset
            cnt = max(0.0, min(1.0, cnt))
        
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

    def _apply_memory_bias(self, base_cnt: float, patient_id: Optional[str], scenario: str) -> float:
        """Apply historical bias from episodic memory to the base CNT value.
        
        Uses a hybrid approach: 70% base mechanical calculation, 30% patient history.
        If no history exists, returns base CNT unchanged.
        """
        if not self._memory or not patient_id:
            return base_cnt
        
        # Load patient-specific priors
        priors = self._memory.load_priors(patient_id)
        scenario_prior = next((p for p in priors if p.scenario == scenario), None)
        
        if not scenario_prior or scenario_prior.episodes < 3:
            # Need at least 3 episodes to apply meaningful bias
            return base_cnt
        
        # Calculate historical bias relative to neutral (0.5)
        historical_bias = scenario_prior.mean_cnt - 0.5
        
        # Weighted combination: 70% mechanical, 30% historical
        adjusted_cnt = (0.7 * base_cnt) + (0.3 * scenario_prior.mean_cnt)
        adjusted_cnt = max(0.0, min(1.0, adjusted_cnt))
        
        return adjusted_cnt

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
