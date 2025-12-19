"""
CNT Signal Sources: Physiologically Grounded Pain-Like Signals for Digital Knee Twin

This module implements CNT signal sources classified by their alignment with
human pain mechanisms, as required for scientific defensibility.

Signal Tiers:
- Tier 1 (Primary): Direct pain generators via mechanonociception
- Tier 2 (Upstream): Risk factors that cause Tier 1 conditions
- Tier 3 (Predictive): Correlates/covariates, not pain generators
- Tier 4 (System): Non-CNT system health signals

Reference: CNT_SIGNAL_TAXONOMY.md
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
# Signal Tier Classification
# ============================================================================

class SignalTier(Enum):
    """Classification of signal sources by pain mechanism alignment."""
    
    PRIMARY = 1      # Direct pain generators (mechanonociception, injury)
    UPSTREAM = 2     # Risk factors that cause primary signals
    PREDICTIVE = 3   # Correlates/covariates, not pain generators
    SYSTEM = 4       # Non-CNT system health signals


# ============================================================================
# Data Classes for Inputs
# ============================================================================

@dataclass
class MechanicalState:
    """Complete mechanical state of the knee at a single timestep."""
    
    time: float
    
    # Basic stress/strain (always available)
    stress: float
    strain: float
    shear: float
    
    # Forces (N) - for overload detection
    compressive_force: float = 0.0
    shear_force: float = 0.0
    ground_reaction_force: Optional[np.ndarray] = None
    
    # Moments (Nm)
    flexion_moment: float = 0.0
    
    # Pressures (MPa) - cartilage loading
    peak_contact_pressure: float = 0.0
    mean_contact_pressure: float = 0.0
    contact_area: float = 100.0  # mm²
    
    # Kinematics (degrees)
    flexion_angle: float = 0.0
    angular_velocity: float = 0.0
    varus_valgus_angle: float = 0.0
    rotation_angle: float = 0.0
    
    # Translations (mm) - for instability
    anterior_translation: float = 0.0
    medial_translation: float = 0.0
    
    # Ligament strains (ratio, 0-1) - for tissue failure
    acl_strain: float = 0.0
    pcl_strain: float = 0.0
    mcl_strain: float = 0.0
    lcl_strain: float = 0.0
    
    # Meniscal loading
    meniscal_stress: float = 0.0
    
    # Energy (J)
    kinetic_energy: float = 0.0
    potential_energy: float = 0.0
    
    # Optional detailed data
    acceleration: Optional[np.ndarray] = None
    landmark_positions: Optional[Dict[str, np.ndarray]] = None
    marker_positions: Optional[Dict[str, np.ndarray]] = None
    muscle_activations: Optional[Dict[str, np.ndarray]] = None
    has_penetration: bool = False
    penetration_depth: float = 0.0


@dataclass
class Context:
    """Contextual information for CNT computation."""
    
    task_type: str = "unknown"  # "gait", "rehabilitation", "squat", etc.
    pathology: str = "normal"   # "acl_deficient", "osteoarthritis", etc.
    phase: str = "unknown"      # "stance", "swing", "loading", etc.
    dt: float = 0.02            # Time step (s)
    patient_id: Optional[str] = None
    
    # Patient-specific factors
    body_weight_N: float = 750.0  # ~75kg
    age_years: int = 50
    chronicity: str = "acute"     # "acute", "subacute", "chronic"


@dataclass
class SensorData:
    """Real sensor measurements for system health checks."""
    mocap: Optional["MocapData"] = None
    imu: Optional["IMUData"] = None
    force_plate: Optional["ForcePlateData"] = None
    emg: Optional["EMGData"] = None


@dataclass
class MocapData:
    marker_positions: Dict[str, np.ndarray]
    confidence: float = 1.0


@dataclass
class IMUData:
    flexion_angle: float
    acceleration: np.ndarray
    confidence: float = 1.0


@dataclass
class ForcePlateData:
    force: np.ndarray
    confidence: float = 1.0


@dataclass
class EMGData:
    activations: Dict[str, np.ndarray]
    confidence: float = 1.0


@dataclass
class SolverInfo:
    residual: float = 0.0
    iterations: int = 0
    condition_number: float = 1.0
    has_nan: bool = False
    has_inf: bool = False


# ============================================================================
# Helper Functions
# ============================================================================

def sigmoid(x: float, steepness: float = 1.0) -> float:
    """Sigmoid activation function."""
    return 1.0 / (1.0 + math.exp(-max(-20, min(20, steepness * x))))


def relu(x: float) -> float:
    """Rectified linear unit."""
    return max(0.0, x)


def smooth_threshold(x: float, threshold: float, sharpness: float = 10.0) -> float:
    """Smooth threshold activation (nociceptor-like)."""
    return sigmoid((x - threshold) * sharpness)


# ============================================================================
# Abstract Base Class
# ============================================================================

class SignalSource(ABC):
    """Abstract base class for CNT signal sources."""
    
    @abstractmethod
    def compute(self, **kwargs) -> float:
        """Compute signal value [0, 1]."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Signal source name."""
        pass
    
    @property
    @abstractmethod
    def tier(self) -> SignalTier:
        """Signal tier classification."""
        pass
    
    @property
    def is_pain_generator(self) -> bool:
        """Whether this signal directly generates pain."""
        return self.tier in (SignalTier.PRIMARY, SignalTier.UPSTREAM)


# ============================================================================
# TIER 1: PRIMARY PAIN GENERATORS
# ============================================================================

@dataclass
class OverloadSignal(SignalSource):
    """
    TIER 1: Non-physiological load detection.
    
    Biological mechanism: Mechanonociceptors in periarticular tissues,
    subchondral bone, and joint capsule respond to excessive forces.
    
    Evidence: Bone marrow lesions from overloading correlate strongly
    with knee pain (Felson et al., 2001).
    """
    
    # Thresholds based on biomechanics literature
    # Reference: Kutzner et al., 2010 (instrumented knee implants)
    max_compressive_force_N: float = 3500.0    # ~5x BW, high activity
    max_shear_force_N: float = 600.0           # Anterior-posterior
    max_contact_pressure_MPa: float = 10.0     # Cartilage tolerance
    
    # Threshold activation (nociceptor-like)
    activation_threshold: float = 0.7  # Fraction of max before signal rises
    
    @property
    def name(self) -> str:
        return "overload"
    
    @property
    def tier(self) -> SignalTier:
        return SignalTier.PRIMARY
    
    def compute(self, state: MechanicalState, context: Optional[Context] = None, **kwargs) -> float:
        """Compute overload signal [0, 1]."""
        
        context = context or Context()
        
        # Adjust thresholds by body weight
        bw_factor = context.body_weight_N / 750.0
        adj_max_comp = self.max_compressive_force_N * bw_factor
        adj_max_shear = self.max_shear_force_N * bw_factor
        
        signals = []
        
        # 1. Compressive force (primary driver of cartilage/bone pain)
        if adj_max_comp > 0:
            comp_ratio = state.compressive_force / adj_max_comp
            signals.append(smooth_threshold(comp_ratio, self.activation_threshold))
        
        # 2. Shear force (ACL/meniscus loading)
        if adj_max_shear > 0:
            shear_ratio = state.shear_force / adj_max_shear
            signals.append(smooth_threshold(shear_ratio, self.activation_threshold))
        
        # 3. Contact pressure (direct cartilage stress)
        if self.max_contact_pressure_MPa > 0:
            pressure_ratio = state.peak_contact_pressure / self.max_contact_pressure_MPa
            signals.append(smooth_threshold(pressure_ratio, self.activation_threshold))
        
        # 4. Fallback: use basic stress/strain if detailed data unavailable
        if not signals or all(s < 0.01 for s in signals):
            stress_ratio = state.stress / 0.8
            strain_ratio = state.strain / 0.7
            signals.append(smooth_threshold(max(stress_ratio, strain_ratio), self.activation_threshold))
        
        # Maximum signal (most severe loading pathway)
        return min(1.0, max(signals))


@dataclass
class TissueFailureSignal(SignalSource):
    """
    TIER 1: Tissue damage/failure detection.
    
    Biological mechanism: Structural failure (ligament rupture, meniscal tear)
    activates nociceptors and triggers inflammatory cascade.
    
    Evidence: Acute ligament injuries are immediately painful; meniscal
    tears cause mechanical irritation and effusion.
    """
    
    # Strain limits based on tissue biomechanics
    # Reference: Butler et al., 1986; Noyes & Grood, 1976
    acl_failure_strain: float = 0.15      # ~15% strain to failure
    pcl_failure_strain: float = 0.20
    mcl_failure_strain: float = 0.15
    lcl_failure_strain: float = 0.12
    
    # Warning thresholds (nociception begins before failure)
    warning_fraction: float = 0.6  # Signal starts at 60% of failure strain
    
    # Meniscal damage threshold (normalized stress)
    meniscal_damage_threshold: float = 0.7
    
    @property
    def name(self) -> str:
        return "tissue_failure"
    
    @property
    def tier(self) -> SignalTier:
        return SignalTier.PRIMARY
    
    def compute(self, state: MechanicalState, **kwargs) -> float:
        """Compute tissue failure signal [0, 1]."""
        
        signals = []
        
        # Ligament strain signals
        ligaments = [
            (state.acl_strain, self.acl_failure_strain, "ACL"),
            (state.pcl_strain, self.pcl_failure_strain, "PCL"),
            (state.mcl_strain, self.mcl_failure_strain, "MCL"),
            (state.lcl_strain, self.lcl_failure_strain, "LCL"),
        ]
        
        for strain, failure_strain, name in ligaments:
            if failure_strain > 0:
                warning_threshold = failure_strain * self.warning_fraction
                if strain > warning_threshold:
                    # Gradual signal from warning to failure
                    danger_range = failure_strain - warning_threshold
                    severity = (strain - warning_threshold) / danger_range
                    signals.append(min(1.0, severity))
        
        # Meniscal stress signal
        if state.meniscal_stress > self.meniscal_damage_threshold:
            meniscal_signal = (state.meniscal_stress - self.meniscal_damage_threshold) / (1.0 - self.meniscal_damage_threshold)
            signals.append(min(1.0, meniscal_signal))
        
        # High shear as tissue damage proxy
        if state.shear > 0.6:
            signals.append((state.shear - 0.6) / 0.4)
        
        return min(1.0, max(signals) if signals else 0.0)


@dataclass
class AccumulatedStressSignal(SignalSource):
    """
    TIER 1: Chronic/accumulated stress detection.
    
    Biological mechanism: Repetitive sub-threshold loading leads to:
    - Microtrauma accumulation
    - Synovitis (joint inflammation)
    - Tendinopathy
    - Cartilage degradation
    
    Evidence: This is the dominant mechanism in knee OA pain trajectories
    (Felson, 2013; Hunter & Bierma-Zeinstra, 2019).
    """
    
    # Accumulation parameters
    decay_rate: float = 0.01       # Per-step decay (slow forgetting)
    damage_threshold: float = 0.5  # Level triggering chronic pain signal
    
    # Fatigue parameters (Miner's rule inspired)
    fatigue_exponent: float = 3.0  # Higher stress → disproportionate damage
    endurance_limit: float = 0.25  # Below this, minimal accumulation
    
    # State (mutable)
    _accumulated_damage: float = field(default=0.0, repr=False)
    _stress_history: Deque[float] = field(default_factory=lambda: deque(maxlen=500), repr=False)
    
    @property
    def name(self) -> str:
        return "accumulated_stress"
    
    @property
    def tier(self) -> SignalTier:
        return SignalTier.PRIMARY
    
    def compute(self, state: MechanicalState, context: Optional[Context] = None, **kwargs) -> float:
        """Compute accumulated stress signal [0, 1]."""
        
        context = context or Context()
        dt = context.dt
        
        # 1. Current instantaneous stress (tissue-level)
        instant_stress = self._compute_tissue_stress(state)
        
        # 2. Decay existing damage (recovery)
        decay_factor = self.decay_rate
        if context.chronicity == "chronic":
            decay_factor *= 0.5  # Slower recovery in chronic conditions
        self._accumulated_damage *= (1.0 - decay_factor)
        
        # 3. Accumulate new damage (Miner's rule)
        if instant_stress > self.endurance_limit:
            excess = instant_stress - self.endurance_limit
            damage_increment = (excess ** self.fatigue_exponent) * dt
            self._accumulated_damage += damage_increment
        
        # 4. Track history for trend analysis
        self._stress_history.append(instant_stress)
        
        # 5. Chronic sensitization factor
        if context.chronicity == "chronic" and len(self._stress_history) > 100:
            recent_mean = sum(list(self._stress_history)[-100:]) / 100
            if recent_mean > 0.3:
                self._accumulated_damage *= 1.02  # Sensitization
        
        # Normalize to [0, 1]
        return min(1.0, self._accumulated_damage / self.damage_threshold)
    
    def _compute_tissue_stress(self, state: MechanicalState) -> float:
        """Combine tissue-level stress indicators."""
        # Weighted combination of mechanical quantities
        return (
            0.35 * state.stress +
            0.25 * state.strain +
            0.20 * state.shear +
            0.10 * (state.peak_contact_pressure / 10.0) +
            0.10 * state.meniscal_stress
        )
    
    def reset(self) -> None:
        """Reset accumulation (simulate rest/recovery period)."""
        self._accumulated_damage = 0.0
        self._stress_history.clear()
    
    def get_fatigue_state(self) -> Dict[str, float]:
        """Return fatigue statistics for AMM storage."""
        history = list(self._stress_history)
        return {
            "accumulated_damage": self._accumulated_damage,
            "peak_recent": max(history) if history else 0.0,
            "mean_recent": sum(history) / len(history) if history else 0.0,
            "trend": self._compute_trend() if len(history) > 10 else 0.0,
        }
    
    def _compute_trend(self) -> float:
        """Compute recent stress trend (positive = worsening)."""
        history = list(self._stress_history)
        if len(history) < 20:
            return 0.0
        early = sum(history[:10]) / 10
        late = sum(history[-10:]) / 10
        return late - early


# ============================================================================
# TIER 2: UPSTREAM CONTRIBUTORS (Risk Factors)
# ============================================================================

@dataclass
class InstabilitySignal(SignalSource):
    """
    TIER 2: Joint instability detection.
    
    Biological mechanism: Instability itself doesn't activate nociceptors,
    but causes abnormal shear and strain patterns that trigger Tier 1
    mechanisms (tissue overload, microtrauma).
    
    Evidence: ACL deficiency increases anterior tibial translation,
    which leads to meniscal shear and subsequent pain (Andriacchi et al., 2004).
    """
    
    # Laxity thresholds (mm of translation)
    normal_anterior_translation_mm: float = 4.0   # Healthy limit
    pathological_translation_mm: float = 10.0     # Clear instability
    
    # Angular instability (degrees)
    max_varus_valgus_deg: float = 5.0
    max_pivot_rotation_deg: float = 12.0
    
    # Dynamic instability
    max_jerk_deg_s3: float = 400.0  # Sudden acceleration changes
    
    @property
    def name(self) -> str:
        return "instability"
    
    @property
    def tier(self) -> SignalTier:
        return SignalTier.UPSTREAM
    
    def compute(
        self,
        state: MechanicalState,
        history: Optional[List[MechanicalState]] = None,
        context: Optional[Context] = None,
        **kwargs,
    ) -> float:
        """Compute instability signal [0, 1]."""
        
        history = history or []
        context = context or Context()
        signals = []
        
        # Adjust thresholds for pathology
        if context.pathology == "acl_deficient":
            # In ACL-deficient knees, some laxity is expected
            path_threshold = 8.0  # Higher threshold
        else:
            path_threshold = self.normal_anterior_translation_mm
        
        # 1. Static laxity (translation)
        if state.anterior_translation > path_threshold:
            excess = state.anterior_translation - path_threshold
            max_excess = self.pathological_translation_mm - path_threshold
            signals.append(min(1.0, excess / max(max_excess, 0.1)))
        
        # 2. Varus/valgus instability
        vv_excess = abs(state.varus_valgus_angle) - self.max_varus_valgus_deg
        if vv_excess > 0:
            signals.append(min(1.0, vv_excess / 5.0))
        
        # 3. Rotational instability (pivot shift analog)
        rot_excess = abs(state.rotation_angle) - self.max_pivot_rotation_deg
        if rot_excess > 0:
            signals.append(min(1.0, rot_excess / 8.0))
        
        # 4. Dynamic instability (jerk = sudden control loss)
        if len(history) >= 3:
            jerk = self._compute_jerk(history[-3:] + [state])
            if jerk > self.max_jerk_deg_s3:
                signals.append(min(1.0, (jerk - self.max_jerk_deg_s3) / self.max_jerk_deg_s3))
        
        return min(1.0, max(signals) if signals else 0.0)
    
    def _compute_jerk(self, states: List[MechanicalState]) -> float:
        """Compute angular jerk (3rd derivative)."""
        if len(states) < 3:
            return 0.0
        
        dt = states[1].time - states[0].time
        if dt <= 0:
            return 0.0
        
        velocities = [s.angular_velocity for s in states]
        accels = [(velocities[i+1] - velocities[i]) / dt for i in range(len(velocities)-1)]
        
        if len(accels) < 2:
            return 0.0
        
        return abs((accels[-1] - accels[-2]) / dt)


# ============================================================================
# TIER 3: PREDICTIVE COVARIATES (Correlates, Not Generators)
# ============================================================================

@dataclass
class KinematicDivergenceSignal(SignalSource):
    """
    TIER 3: Expected vs. actual kinematics mismatch.
    
    NOT A PAIN GENERATOR. This signal is useful as a:
    - Predictor of pain (abnormal kinematics → abnormal loading)
    - Indicator of pain adaptation (guarding → altered movement)
    
    The divergence itself is not sensed by nociceptors.
    """
    
    angle_tolerance_deg: float = 5.0
    velocity_tolerance_deg_s: float = 20.0
    
    @property
    def name(self) -> str:
        return "kinematic_divergence"
    
    @property
    def tier(self) -> SignalTier:
        return SignalTier.PREDICTIVE
    
    def compute(
        self,
        state: MechanicalState,
        expected: Optional[MechanicalState] = None,
        context: Optional[Context] = None,
        **kwargs,
    ) -> float:
        """Compute kinematic divergence signal [0, 1]."""
        
        if expected is None:
            return 0.0
        
        errors = []
        
        # Angular position error
        angle_error = abs(state.flexion_angle - expected.flexion_angle)
        errors.append(min(1.0, angle_error / self.angle_tolerance_deg))
        
        # Angular velocity error
        vel_error = abs(state.angular_velocity - expected.angular_velocity)
        errors.append(min(1.0, vel_error / self.velocity_tolerance_deg_s))
        
        return sum(errors) / len(errors) if errors else 0.0


@dataclass  
class ConstraintProxySignal(SignalSource):
    """
    TIER 3: Model constraint violations as proxy for extreme configurations.
    
    NOT A PAIN GENERATOR unless the constraint maps to actual tissue failure
    (in which case, use TissueFailureSignal).
    
    This tracks configurations that are biomechanically implausible.
    """
    
    min_flexion_deg: float = -5.0
    max_flexion_deg: float = 145.0
    
    @property
    def name(self) -> str:
        return "constraint_proxy"
    
    @property
    def tier(self) -> SignalTier:
        return SignalTier.PREDICTIVE
    
    def compute(self, state: MechanicalState, **kwargs) -> float:
        """Compute constraint violation proxy [0, 1]."""
        
        violations = []
        
        # ROM violations
        if state.flexion_angle < self.min_flexion_deg:
            violations.append((self.min_flexion_deg - state.flexion_angle) / 10.0)
        if state.flexion_angle > self.max_flexion_deg:
            violations.append((state.flexion_angle - self.max_flexion_deg) / 15.0)
        
        # Penetration (geometry violation)
        if state.has_penetration:
            violations.append(min(1.0, state.penetration_depth / 2.0))
        
        return min(1.0, max(violations) if violations else 0.0)


# ============================================================================
# TIER 4: SYSTEM HEALTH SIGNALS (Non-CNT)
# ============================================================================

@dataclass
class MultimodalInconsistencySignal(SignalSource):
    """
    TIER 4: Measurement vs. model mismatch.
    
    NOT A PAIN SIGNAL. This is a data quality / state estimation alarm.
    Track separately for simulator reliability, do NOT include in CNT.
    """
    
    mocap_tolerance_mm: float = 5.0
    imu_tolerance_deg: float = 3.0
    
    @property
    def name(self) -> str:
        return "multimodal_inconsistency"
    
    @property
    def tier(self) -> SignalTier:
        return SignalTier.SYSTEM
    
    def compute(
        self,
        state: MechanicalState,
        sensor_data: Optional[SensorData] = None,
        **kwargs,
    ) -> float:
        """Compute multimodal inconsistency [0, 1]. NOT for CNT."""
        
        if sensor_data is None:
            return 0.0
        
        inconsistencies = []
        
        if sensor_data.imu is not None:
            angle_error = abs(state.flexion_angle - sensor_data.imu.flexion_angle)
            inconsistencies.append(min(1.0, angle_error / self.imu_tolerance_deg))
        
        return sum(inconsistencies) / len(inconsistencies) if inconsistencies else 0.0


@dataclass
class ComputationalInstabilitySignal(SignalSource):
    """
    TIER 4: Numerical/solver instability.
    
    NOT A PAIN SIGNAL. This is a simulator health flag.
    Track separately, do NOT include in CNT.
    """
    
    max_residual: float = 1e-4
    max_energy_change_ratio: float = 0.1
    
    @property
    def name(self) -> str:
        return "computational_instability"
    
    @property
    def tier(self) -> SignalTier:
        return SignalTier.SYSTEM
    
    def compute(
        self,
        state: MechanicalState,
        previous_state: Optional[MechanicalState] = None,
        solver_info: Optional[SolverInfo] = None,
        **kwargs,
    ) -> float:
        """Compute computational instability [0, 1]. NOT for CNT."""
        
        signals = []
        
        if solver_info is not None:
            if solver_info.has_nan or solver_info.has_inf:
                return 1.0
            if solver_info.residual > self.max_residual:
                signals.append(min(1.0, math.log10(solver_info.residual / self.max_residual) / 4.0))
        
        if previous_state is not None:
            energy_now = state.kinetic_energy + state.potential_energy
            energy_prev = previous_state.kinetic_energy + previous_state.potential_energy
            if energy_prev > 0:
                ratio = abs(energy_now - energy_prev) / energy_prev
                if ratio > self.max_energy_change_ratio:
                    signals.append(min(1.0, ratio / self.max_energy_change_ratio))
        
        return max(signals) if signals else 0.0


# ============================================================================
# Output Data Classes
# ============================================================================

@dataclass
class CNTOutput:
    """Output of CNT computation."""
    
    cnt_scalar: float
    component_signals: Dict[str, float]
    tier_contributions: Dict[str, float]
    dominant_source: str
    dominant_tier: SignalTier
    timestamp: float


@dataclass
class SystemHealthOutput:
    """Output of system health signals (separate from CNT)."""
    
    multimodal_inconsistency: float
    computational_instability: float
    is_healthy: bool
    warnings: List[str]


# ============================================================================
# Physiologically Grounded CNT Computer
# ============================================================================

class PhysiologicalCNTComputer:
    """
    Computes CNT using physiologically grounded signal weights.
    
    Only Tier 1-3 signals contribute to CNT.
    Tier 4 signals are tracked separately for system health.
    """
    
    # Physiologically justified default weights
    DEFAULT_WEIGHTS = {
        # Tier 1: Primary pain generators (75%)
        "overload": 0.30,
        "tissue_failure": 0.25,
        "accumulated_stress": 0.20,
        
        # Tier 2: Upstream contributors (15%)
        "instability": 0.15,
        
        # Tier 3: Predictive covariates (10%)
        "kinematic_divergence": 0.05,
        "constraint_proxy": 0.05,
    }
    
    # Pathology-specific weight adjustments
    PATHOLOGY_WEIGHTS = {
        "acl_deficient": {
            "overload": 0.25,
            "tissue_failure": 0.20,
            "accumulated_stress": 0.20,
            "instability": 0.25,
            "kinematic_divergence": 0.05,
            "constraint_proxy": 0.05,
        },
        "osteoarthritis": {
            "overload": 0.25,
            "tissue_failure": 0.15,
            "accumulated_stress": 0.35,
            "instability": 0.10,
            "kinematic_divergence": 0.10,
            "constraint_proxy": 0.05,
        },
        "post_surgical": {
            "overload": 0.35,
            "tissue_failure": 0.25,
            "accumulated_stress": 0.15,
            "instability": 0.10,
            "kinematic_divergence": 0.10,
            "constraint_proxy": 0.05,
        },
        "meniscus_overload": {
            "overload": 0.30,
            "tissue_failure": 0.30,
            "accumulated_stress": 0.20,
            "instability": 0.10,
            "kinematic_divergence": 0.05,
            "constraint_proxy": 0.05,
        },
    }
    
    def __init__(self, pathology: str = "normal"):
        """Initialize with pathology-specific weights."""
        
        # CNT signal sources (Tiers 1-3 only)
        self.overload = OverloadSignal()
        self.tissue_failure = TissueFailureSignal()
        self.accumulated_stress = AccumulatedStressSignal()
        self.instability = InstabilitySignal()
        self.kinematic_divergence = KinematicDivergenceSignal()
        self.constraint_proxy = ConstraintProxySignal()
        
        # System health signals (Tier 4, separate)
        self.multimodal = MultimodalInconsistencySignal()
        self.computational = ComputationalInstabilitySignal()
        
        # Set weights
        self.weights = self.PATHOLOGY_WEIGHTS.get(pathology, self.DEFAULT_WEIGHTS).copy()
        self.pathology = pathology
        
        # State tracking
        self._history: List[MechanicalState] = []
        self._max_history = 20
    
    def compute(
        self,
        current_state: MechanicalState,
        expected_state: Optional[MechanicalState] = None,
        context: Optional[Context] = None,
        sensor_data: Optional[SensorData] = None,
        solver_info: Optional[SolverInfo] = None,
    ) -> Tuple[CNTOutput, SystemHealthOutput]:
        """
        Compute CNT and system health signals.
        
        Returns:
            Tuple of (CNTOutput, SystemHealthOutput)
        """
        
        context = context or Context(pathology=self.pathology)
        
        # Update history
        self._history.append(current_state)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]
        
        previous_state = self._history[-2] if len(self._history) >= 2 else None
        
        # ========== Compute Tier 1-3 signals (CNT) ==========
        signals = {
            # Tier 1: Primary
            "overload": self.overload.compute(state=current_state, context=context),
            "tissue_failure": self.tissue_failure.compute(state=current_state),
            "accumulated_stress": self.accumulated_stress.compute(state=current_state, context=context),
            
            # Tier 2: Upstream
            "instability": self.instability.compute(
                state=current_state,
                history=self._history[:-1],
                context=context,
            ),
            
            # Tier 3: Predictive
            "kinematic_divergence": self.kinematic_divergence.compute(
                state=current_state,
                expected=expected_state,
                context=context,
            ),
            "constraint_proxy": self.constraint_proxy.compute(state=current_state),
        }
        
        # Compute weighted CNT
        cnt_scalar = sum(signals[name] * self.weights[name] for name in signals)
        cnt_scalar = min(1.0, max(0.0, cnt_scalar))
        
        # Tier contributions
        tier_contributions = {
            "primary": signals["overload"] * self.weights["overload"] +
                       signals["tissue_failure"] * self.weights["tissue_failure"] +
                       signals["accumulated_stress"] * self.weights["accumulated_stress"],
            "upstream": signals["instability"] * self.weights["instability"],
            "predictive": signals["kinematic_divergence"] * self.weights["kinematic_divergence"] +
                          signals["constraint_proxy"] * self.weights["constraint_proxy"],
        }
        
        # Dominant source
        dominant_source = max(signals, key=lambda k: signals[k] * self.weights[k])
        dominant_tier = self._get_tier(dominant_source)
        
        cnt_output = CNTOutput(
            cnt_scalar=round(cnt_scalar, 4),
            component_signals={k: round(v, 4) for k, v in signals.items()},
            tier_contributions={k: round(v, 4) for k, v in tier_contributions.items()},
            dominant_source=dominant_source,
            dominant_tier=dominant_tier,
            timestamp=current_state.time,
        )
        
        # ========== Compute Tier 4 signals (System Health) ==========
        mm_signal = self.multimodal.compute(state=current_state, sensor_data=sensor_data)
        comp_signal = self.computational.compute(
            state=current_state,
            previous_state=previous_state,
            solver_info=solver_info,
        )
        
        warnings = []
        if mm_signal > 0.5:
            warnings.append("High multimodal inconsistency - check sensor calibration")
        if comp_signal > 0.3:
            warnings.append("Computational instability detected - check solver parameters")
        
        system_output = SystemHealthOutput(
            multimodal_inconsistency=round(mm_signal, 4),
            computational_instability=round(comp_signal, 4),
            is_healthy=(mm_signal < 0.5 and comp_signal < 0.3),
            warnings=warnings,
        )
        
        return cnt_output, system_output
    
    def _get_tier(self, signal_name: str) -> SignalTier:
        """Get tier for signal name."""
        tier_map = {
            "overload": SignalTier.PRIMARY,
            "tissue_failure": SignalTier.PRIMARY,
            "accumulated_stress": SignalTier.PRIMARY,
            "instability": SignalTier.UPSTREAM,
            "kinematic_divergence": SignalTier.PREDICTIVE,
            "constraint_proxy": SignalTier.PREDICTIVE,
        }
        return tier_map.get(signal_name, SignalTier.PREDICTIVE)
    
    def set_pathology(self, pathology: str) -> None:
        """Update weights for new pathology."""
        self.pathology = pathology
        self.weights = self.PATHOLOGY_WEIGHTS.get(pathology, self.DEFAULT_WEIGHTS).copy()
    
    def reset(self) -> None:
        """Reset stateful components."""
        self._history.clear()
        self.accumulated_stress.reset()
    
    def get_weight_rationale(self) -> Dict[str, str]:
        """Return rationale for current weights."""
        return {
            "overload": "Direct mechanonociception via periarticular tissues and subchondral bone",
            "tissue_failure": "Acute injury activates nociceptors + triggers inflammatory cascade",
            "accumulated_stress": "Chronic microtrauma pathway - dominant in OA pain",
            "instability": "Upstream risk factor causing abnormal loading patterns",
            "kinematic_divergence": "Predictive covariate, not pain generator",
            "constraint_proxy": "Proxy for extreme configurations, not pain generator",
        }


# ============================================================================
# Backward Compatibility: CompositeCNTComputer alias
# ============================================================================

# Alias for backward compatibility
CompositeCNTComputer = PhysiologicalCNTComputer
