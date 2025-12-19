"""
Computational Phase Model for Pain-like Signals

Detects pain-like phases (0-4) from CNT dynamics without human labels.
Based on the dynamics of rule-based CNT signals.

Phases:
- Phase 0 (Safe): CNT < threshold, stable
- Phase 1 (Alarm): CNT spike, rapid increase
- Phase 2 (Adaptation): CNT elevated but stable
- Phase 3 (Sensitized): CNT high, slow decay
- Phase 4 (Impairment): CNT very high, task failure
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Tuple
import numpy as np


class PainPhase(IntEnum):
    """Pain-like phases based on CNT dynamics."""
    SAFE = 0          # CNT < 0.2, stable
    ALARM = 1         # CNT spike > 0.3, rapid increase
    ADAPTATION = 2    # CNT 0.3-0.5, elevated but stable
    SENSITIZED = 3    # CNT > 0.5, slow decay
    IMPAIRMENT = 4    # CNT > 0.7, task failure


@dataclass
class PhaseTransition:
    """Represents a transition between phases."""
    from_phase: PainPhase
    to_phase: PainPhase
    time: float
    cnt_value: float
    trigger: str  # Reason for transition


@dataclass
class PhaseState:
    """Current phase state at a time point."""
    phase: PainPhase
    time: float
    cnt: float
    cnt_velocity: float  # Rate of change
    cnt_acceleration: float  # Second derivative
    stability: float  # How stable the phase is (0-1)
    confidence: float  # Confidence in phase assignment (0-1)


class PhaseDetector:
    """
    Detects pain-like phases from CNT dynamics.
    
    Uses rule-based detection based on:
    - CNT magnitude
    - CNT velocity (rate of change)
    - CNT acceleration (second derivative)
    - Temporal stability
    """
    
    def __init__(
        self,
        safe_threshold: float = 0.2,
        alarm_threshold: float = 0.3,
        adaptation_max: float = 0.5,
        sensitized_threshold: float = 0.5,
        impairment_threshold: float = 0.7,
        velocity_threshold: float = 0.1,  # Per second
        stability_window: int = 5,  # Frames for stability check
    ):
        """
        Initialize phase detector.
        
        Args:
            safe_threshold: CNT below this is Phase 0 (Safe)
            alarm_threshold: CNT spike above this triggers Phase 1 (Alarm)
            adaptation_max: CNT below this in stable state is Phase 2 (Adaptation)
            sensitized_threshold: CNT above this is Phase 3 (Sensitized)
            impairment_threshold: CNT above this is Phase 4 (Impairment)
            velocity_threshold: Rate of change threshold for alarm detection
            stability_window: Number of frames to check for stability
        """
        self.safe_threshold = safe_threshold
        self.alarm_threshold = alarm_threshold
        self.adaptation_max = adaptation_max
        self.sensitized_threshold = sensitized_threshold
        self.impairment_threshold = impairment_threshold
        self.velocity_threshold = velocity_threshold
        self.stability_window = stability_window
    
    def compute_derivatives(
        self,
        cnt_values: np.ndarray,
        times: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute first and second derivatives of CNT.
        
        Args:
            cnt_values: CNT values over time
            times: Time points
            
        Returns:
            Tuple of (velocities, accelerations)
        """
        if len(cnt_values) < 2:
            return np.zeros_like(cnt_values), np.zeros_like(cnt_values)
        
        # First derivative (velocity)
        velocities = np.gradient(cnt_values, times)
        
        # Second derivative (acceleration)
        accelerations = np.gradient(velocities, times)
        
        return velocities, accelerations
    
    def compute_stability(
        self,
        cnt_values: np.ndarray,
        idx: int,
    ) -> float:
        """
        Compute stability of CNT around a time point.
        
        Args:
            cnt_values: CNT values
            idx: Current index
            
        Returns:
            Stability score (0-1), higher = more stable
        """
        window = self.stability_window
        start = max(0, idx - window // 2)
        end = min(len(cnt_values), idx + window // 2 + 1)
        
        if end - start < 2:
            return 0.5  # Default stability
        
        window_values = cnt_values[start:end]
        std = np.std(window_values)
        mean = np.mean(window_values)
        
        # Stability: inverse of coefficient of variation
        if mean > 0:
            cv = std / mean
            stability = 1.0 / (1.0 + cv)
        else:
            stability = 1.0
        
        return np.clip(stability, 0.0, 1.0)
    
    def detect_phase(
        self,
        cnt: float,
        velocity: float,
        acceleration: float,
        stability: float,
        previous_phase: Optional[PainPhase] = None,
    ) -> Tuple[PainPhase, str]:
        """
        Detect phase from current CNT state.
        
        Args:
            cnt: Current CNT value
            velocity: CNT velocity (rate of change)
            acceleration: CNT acceleration
            stability: Stability score
            previous_phase: Previous phase (for transition logic)
            
        Returns:
            Tuple of (detected_phase, reason)
        """
        # Phase 4: Impairment (very high CNT)
        if cnt >= self.impairment_threshold:
            return PainPhase.IMPAIRMENT, f"CNT {cnt:.3f} >= {self.impairment_threshold} (impairment threshold)"
        
        # Phase 3: Sensitized (high CNT, slow decay)
        if cnt >= self.sensitized_threshold:
            # Check if decaying slowly (negative velocity but small)
            if velocity < 0 and abs(velocity) < self.velocity_threshold * 0.5:
                return PainPhase.SENSITIZED, f"CNT {cnt:.3f} >= {self.sensitized_threshold}, slow decay"
            else:
                return PainPhase.SENSITIZED, f"CNT {cnt:.3f} >= {self.sensitized_threshold}"
        
        # Phase 1: Alarm (rapid increase)
        if velocity > self.velocity_threshold and cnt >= self.alarm_threshold:
            return PainPhase.ALARM, f"Rapid increase (velocity {velocity:.3f}/s), CNT {cnt:.3f}"
        
        # Phase 2: Adaptation (elevated but stable)
        if self.alarm_threshold <= cnt < self.adaptation_max and stability > 0.6:
            return PainPhase.ADAPTATION, f"Elevated CNT {cnt:.3f}, stable (stability {stability:.2f})"
        
        # Phase 0: Safe (low CNT)
        if cnt < self.safe_threshold:
            return PainPhase.SAFE, f"CNT {cnt:.3f} < {self.safe_threshold} (safe threshold)"
        
        # Default: transition state (between phases)
        # Use previous phase if available, otherwise safe
        if previous_phase is not None:
            return previous_phase, f"Transition state, maintaining {previous_phase.name}"
        else:
            return PainPhase.SAFE, "Default: safe"
    
    def detect_phases(
        self,
        cnt_values: np.ndarray,
        times: np.ndarray,
    ) -> List[PhaseState]:
        """
        Detect phases for a sequence of CNT values.
        
        Args:
            cnt_values: CNT values over time
            times: Time points
            
        Returns:
            List of PhaseState objects
        """
        if len(cnt_values) == 0:
            return []
        
        # Compute derivatives
        velocities, accelerations = self.compute_derivatives(cnt_values, times)
        
        # Detect phases
        phase_states = []
        previous_phase = None
        
        for i in range(len(cnt_values)):
            cnt = cnt_values[i]
            velocity = velocities[i]
            acceleration = accelerations[i]
            stability = self.compute_stability(cnt_values, i)
            
            phase, reason = self.detect_phase(
                cnt, velocity, acceleration, stability, previous_phase
            )
            
            # Compute confidence
            confidence = self._compute_confidence(
                cnt, velocity, acceleration, stability, phase
            )
            
            phase_state = PhaseState(
                phase=phase,
                time=times[i],
                cnt=cnt,
                cnt_velocity=velocity,
                cnt_acceleration=acceleration,
                stability=stability,
                confidence=confidence,
            )
            
            phase_states.append(phase_state)
            previous_phase = phase
        
        return phase_states
    
    def _compute_confidence(
        self,
        cnt: float,
        velocity: float,
        acceleration: float,
        stability: float,
        phase: PainPhase,
    ) -> float:
        """Compute confidence in phase assignment."""
        confidence = 1.0
        
        # Reduce confidence if near thresholds
        if phase == PainPhase.SAFE:
            if cnt > self.safe_threshold * 0.8:
                confidence *= 0.8
        elif phase == PainPhase.ALARM:
            if abs(velocity) < self.velocity_threshold * 0.5:
                confidence *= 0.7
        elif phase == PainPhase.ADAPTATION:
            if stability < 0.5:
                confidence *= 0.6
        elif phase == PainPhase.SENSITIZED:
            if cnt < self.sensitized_threshold * 1.1:
                confidence *= 0.8
        elif phase == PainPhase.IMPAIRMENT:
            if cnt < self.impairment_threshold * 1.1:
                confidence *= 0.8
        
        return np.clip(confidence, 0.0, 1.0)
    
    def detect_transitions(
        self,
        phase_states: List[PhaseState],
    ) -> List[PhaseTransition]:
        """
        Detect phase transitions.
        
        Args:
            phase_states: List of phase states
            
        Returns:
            List of phase transitions
        """
        transitions = []
        
        for i in range(1, len(phase_states)):
            prev_state = phase_states[i - 1]
            curr_state = phase_states[i]
            
            if prev_state.phase != curr_state.phase:
                transition = PhaseTransition(
                    from_phase=prev_state.phase,
                    to_phase=curr_state.phase,
                    time=curr_state.time,
                    cnt_value=curr_state.cnt,
                    trigger=f"CNT {curr_state.cnt:.3f}, velocity {curr_state.cnt_velocity:.3f}/s",
                )
                transitions.append(transition)
        
        return transitions


def get_phase_name(phase: PainPhase) -> str:
    """Get human-readable phase name."""
    names = {
        PainPhase.SAFE: "Safe",
        PainPhase.ALARM: "Alarm",
        PainPhase.ADAPTATION: "Adaptation",
        PainPhase.SENSITIZED: "Sensitized",
        PainPhase.IMPAIRMENT: "Impairment",
    }
    return names.get(phase, "Unknown")


def get_phase_description(phase: PainPhase) -> str:
    """Get phase description."""
    descriptions = {
        PainPhase.SAFE: "Low, stable CNT. Healthy knee state.",
        PainPhase.ALARM: "Rapid CNT increase. Acute threat detected.",
        PainPhase.ADAPTATION: "Elevated but stable CNT. Coping mechanisms active.",
        PainPhase.SENSITIZED: "High CNT with slow decay. Chronic sensitization.",
        PainPhase.IMPAIRMENT: "Very high CNT. Movement impairment likely.",
    }
    return descriptions.get(phase, "Unknown phase")

