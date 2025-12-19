# CNT Signal Sources: Pain-Like Signals for Digital Knee Twin

## Overview

This document maps 7 categories of pain-like signals to concrete computational implementations. These signals form the basis for the Computational Nociceptive Trace (CNT) in the Nociceptive AI framework.

The composite CNT signal is computed as:

```
c_t = Σᵢ wᵢ · σᵢ(sᵢ(x_t, x̂_t, s_t))
```

Where:
- `sᵢ` = raw signal from source i
- `σᵢ` = activation function (threshold, sigmoid, etc.)
- `wᵢ` = learned weight for signal contribution

---

## 1. Non-Physiological Load (Overload)

### Biological Analog
Nociceptors respond to excessive mechanical forces that risk tissue damage.

### Digital Twin Signal
Forces/moments exceeding physiologically plausible ranges for the specific joint configuration.

### Implementation

```python
@dataclass
class OverloadSignal:
    """Signal 1: Non-physiological load detection."""
    
    # Thresholds based on literature (adjustable per patient)
    max_compressive_force_N: float = 4500.0    # ~6x body weight during jumping
    max_shear_force_N: float = 800.0           # ACL rupture threshold ~2000N
    max_flexion_moment_Nm: float = 200.0       # High activity threshold
    max_contact_pressure_MPa: float = 12.0     # Cartilage damage threshold
    
    def compute(self, state: MechanicalState) -> float:
        """Compute overload signal [0, 1]."""
        
        violations = []
        
        # Compressive force ratio
        comp_ratio = state.compressive_force / self.max_compressive_force_N
        violations.append(max(0, comp_ratio - 1.0))
        
        # Shear force ratio
        shear_ratio = state.shear_force / self.max_shear_force_N
        violations.append(max(0, shear_ratio - 1.0))
        
        # Moment ratio
        moment_ratio = state.flexion_moment / self.max_flexion_moment_Nm
        violations.append(max(0, moment_ratio - 1.0))
        
        # Contact pressure ratio
        pressure_ratio = state.peak_contact_pressure / self.max_contact_pressure_MPa
        violations.append(max(0, pressure_ratio - 1.0))
        
        # Combine violations (max or weighted sum)
        raw_signal = max(violations)  # Most severe violation
        
        # Apply sigmoid activation for gradual response
        return sigmoid(raw_signal * 5.0)  # Steepness factor
```

### Data Sources
- OpenSim: Joint reaction forces, muscle forces
- FEBio: Contact pressure, stress tensors
- Derived: Moment arms × forces

---

## 2. Instability (Deviation from Normal Joint Mechanics)

### Biological Analog
Proprioceptive alarm when joint moves in unexpected/unstable ways.

### Digital Twin Signal
Dynamic instability in joint kinematics: excessive laxity, sudden jerks, or oscillations.

### Implementation

```python
@dataclass
class InstabilitySignal:
    """Signal 2: Joint instability detection."""
    
    # Laxity thresholds
    max_anterior_translation_mm: float = 8.0   # ACL-deficient threshold
    max_varus_valgus_deg: float = 5.0          # Medial/lateral laxity
    max_rotation_deg: float = 15.0             # Pivot shift indicator
    
    # Dynamic thresholds
    max_jerk_deg_s3: float = 500.0             # Sudden acceleration changes
    max_oscillation_amplitude_deg: float = 3.0
    
    def compute(self, state: MechanicalState, history: List[MechanicalState]) -> float:
        """Compute instability signal [0, 1]."""
        
        signals = []
        
        # 1. Laxity violations
        ant_trans = abs(state.anterior_translation)
        signals.append(relu(ant_trans - self.max_anterior_translation_mm) / 4.0)
        
        vv_angle = abs(state.varus_valgus_angle)
        signals.append(relu(vv_angle - self.max_varus_valgus_deg) / 3.0)
        
        # 2. Dynamic instability (jerk)
        if len(history) >= 3:
            jerk = self._compute_jerk(history[-3:])
            signals.append(relu(jerk - self.max_jerk_deg_s3) / self.max_jerk_deg_s3)
        
        # 3. Oscillation detection
        if len(history) >= 10:
            osc_amplitude = self._detect_oscillation(history[-10:])
            signals.append(relu(osc_amplitude - self.max_oscillation_amplitude_deg) / 2.0)
        
        return min(1.0, sum(signals) / len(signals) * 2.0)
    
    def _compute_jerk(self, states: List[MechanicalState]) -> float:
        """Third derivative of position (acceleration change)."""
        if len(states) < 3:
            return 0.0
        dt = states[1].time - states[0].time
        accel = [(states[i+1].angular_velocity - states[i].angular_velocity) / dt 
                 for i in range(len(states)-1)]
        jerk = (accel[1] - accel[0]) / dt
        return abs(jerk)
    
    def _detect_oscillation(self, states: List[MechanicalState]) -> float:
        """Detect oscillatory behavior via FFT or zero-crossing."""
        angles = [s.flexion_angle for s in states]
        # Detrend and compute amplitude
        detrended = np.array(angles) - np.mean(angles)
        return np.max(np.abs(detrended))
```

### Data Sources
- OpenSim: Joint angles, velocities, accelerations
- IMU/Wearables: Real-time kinematic data
- Derived: Numerical differentiation for jerk

---

## 3. Constraint Violations (Anatomical Limits)

### Biological Analog
Ligament stretch receptors, joint capsule mechanoreceptors at end-range.

### Digital Twin Signal
Internal model constraints are violated (geometry, kinematics, or physics).

### Implementation

```python
@dataclass
class ConstraintViolationSignal:
    """Signal 3: Anatomical constraint violation detection."""
    
    # ROM limits (patient-specific adjustable)
    min_flexion_deg: float = -5.0      # Hyperextension limit
    max_flexion_deg: float = 140.0     # Full flexion limit
    
    # Ligament strain limits
    max_acl_strain: float = 0.06       # 6% strain before damage
    max_pcl_strain: float = 0.08
    max_mcl_strain: float = 0.10
    max_lcl_strain: float = 0.08
    
    # Contact constraints
    min_contact_area_mm2: float = 50.0  # Loss of contact = instability
    
    def compute(self, state: MechanicalState) -> float:
        """Compute constraint violation signal [0, 1]."""
        
        violations = []
        
        # 1. ROM violations
        if state.flexion_angle < self.min_flexion_deg:
            violations.append(
                (self.min_flexion_deg - state.flexion_angle) / 10.0
            )
        if state.flexion_angle > self.max_flexion_deg:
            violations.append(
                (state.flexion_angle - self.max_flexion_deg) / 15.0
            )
        
        # 2. Ligament strain violations
        ligament_strains = [
            (state.acl_strain, self.max_acl_strain, "ACL"),
            (state.pcl_strain, self.max_pcl_strain, "PCL"),
            (state.mcl_strain, self.max_mcl_strain, "MCL"),
            (state.lcl_strain, self.max_lcl_strain, "LCL"),
        ]
        
        for strain, limit, name in ligament_strains:
            if strain > limit * 0.8:  # Warning at 80%
                severity = (strain - limit * 0.8) / (limit * 0.2)
                violations.append(min(1.0, severity))
        
        # 3. Contact loss
        if state.contact_area < self.min_contact_area_mm2:
            violations.append(
                (self.min_contact_area_mm2 - state.contact_area) / self.min_contact_area_mm2
            )
        
        # 4. Penetration/intersection (mesh violations in FE)
        if state.has_penetration:
            violations.append(state.penetration_depth / 2.0)  # mm
        
        return min(1.0, max(violations) if violations else 0.0)
```

### Data Sources
- OpenSim: Ligament lengths, joint angles
- FEBio: Strain fields, contact detection
- Geometry: Mesh intersection checks

---

## 4. Expected vs. Actual Kinematics Divergence

### Biological Analog
Motor prediction error → "something feels wrong" sensation.

### Digital Twin Signal
Deviation between predicted/target movement and actual modeled state.

### Implementation

```python
@dataclass
class KinematicDivergenceSignal:
    """Signal 4: Expected vs. actual kinematics mismatch."""
    
    # Tolerance thresholds (adjustable per task/patient)
    angle_tolerance_deg: float = 5.0
    velocity_tolerance_deg_s: float = 20.0
    trajectory_tolerance_mm: float = 10.0
    
    def compute(
        self,
        actual: MechanicalState,
        expected: MechanicalState,  # From SafeStatePredictor or target trajectory
        context: Context,
    ) -> float:
        """Compute kinematic divergence signal [0, 1]."""
        
        errors = []
        
        # 1. Angular position error
        angle_error = abs(actual.flexion_angle - expected.flexion_angle)
        normalized_angle_error = angle_error / self.angle_tolerance_deg
        errors.append(min(1.0, normalized_angle_error))
        
        # 2. Angular velocity error
        vel_error = abs(actual.angular_velocity - expected.angular_velocity)
        normalized_vel_error = vel_error / self.velocity_tolerance_deg_s
        errors.append(min(1.0, normalized_vel_error))
        
        # 3. 3D trajectory error (patella, tibial landmarks)
        if actual.landmark_positions and expected.landmark_positions:
            traj_error = self._compute_trajectory_error(
                actual.landmark_positions,
                expected.landmark_positions,
            )
            normalized_traj_error = traj_error / self.trajectory_tolerance_mm
            errors.append(min(1.0, normalized_traj_error))
        
        # 4. Gait phase error (if applicable)
        if context.task_type == "gait":
            phase_error = self._compute_phase_error(actual, expected)
            errors.append(phase_error)
        
        # Weight by context importance
        weights = self._get_context_weights(context)
        weighted_sum = sum(e * w for e, w in zip(errors, weights))
        
        return sigmoid(weighted_sum * 2.0 - 1.0)  # Center around 0.5
    
    def _compute_trajectory_error(
        self,
        actual_pos: Dict[str, np.ndarray],
        expected_pos: Dict[str, np.ndarray],
    ) -> float:
        """RMSE of landmark positions."""
        errors = []
        for landmark in actual_pos:
            if landmark in expected_pos:
                diff = actual_pos[landmark] - expected_pos[landmark]
                errors.append(np.linalg.norm(diff))
        return np.mean(errors) if errors else 0.0
    
    def _get_context_weights(self, context: Context) -> List[float]:
        """Context-dependent weighting of error components."""
        if context.task_type == "gait":
            return [0.3, 0.3, 0.2, 0.2]  # Velocity matters
        elif context.task_type == "rehabilitation":
            return [0.5, 0.2, 0.3, 0.0]  # Position accuracy matters
        else:
            return [0.25, 0.25, 0.25, 0.25]
```

### Data Sources
- SafeStatePredictor: Expected state x̂_t
- Rehabilitation targets: Goal trajectories
- Normative data: Standard gait patterns

---

## 5. Accumulated Mechanical Stress (Chronic Signal)

### Biological Analog
Cumulative tissue microtrauma → chronic pain conditions.

### Digital Twin Signal
Stress history accumulation over time, fatigue-like signal.

### Implementation

```python
@dataclass
class AccumulatedStressSignal:
    """Signal 5: Chronic/accumulated stress detection."""
    
    # Accumulation parameters
    decay_rate: float = 0.02      # Per-step decay (forgetting)
    damage_threshold: float = 0.7  # Accumulated level triggering concern
    
    # Cycle counting parameters
    fatigue_exponent: float = 3.0  # Basquin's law exponent
    endurance_limit: float = 0.3   # Below this, no fatigue accumulation
    
    def __init__(self):
        self._accumulated_stress: float = 0.0
        self._stress_history: deque = deque(maxlen=1000)
        self._cycle_counts: Dict[str, int] = defaultdict(int)
    
    def compute(self, state: MechanicalState, dt: float) -> float:
        """Compute accumulated stress signal [0, 1]."""
        
        # 1. Current instantaneous stress
        instant_stress = self._compute_instant_stress(state)
        
        # 2. Accumulate with decay (leaky integrator)
        self._accumulated_stress *= (1.0 - self.decay_rate)
        self._accumulated_stress += instant_stress * dt
        
        # 3. Track history for cycle counting
        self._stress_history.append(instant_stress)
        
        # 4. Fatigue accumulation (Miner's rule approximation)
        if instant_stress > self.endurance_limit:
            fatigue_increment = (instant_stress ** self.fatigue_exponent) * dt
            self._accumulated_stress += fatigue_increment * 0.1
        
        # 5. Normalize to [0, 1]
        return min(1.0, self._accumulated_stress / self.damage_threshold)
    
    def _compute_instant_stress(self, state: MechanicalState) -> float:
        """Combine stress metrics into single value."""
        return 0.4 * state.stress + 0.3 * state.strain + 0.3 * state.shear
    
    def reset(self):
        """Reset accumulation (e.g., after rest period)."""
        self._accumulated_stress = 0.0
        self._stress_history.clear()
    
    def get_fatigue_state(self) -> Dict[str, float]:
        """Return fatigue statistics for AMM storage."""
        return {
            "accumulated_stress": self._accumulated_stress,
            "peak_recent": max(self._stress_history) if self._stress_history else 0.0,
            "mean_recent": np.mean(list(self._stress_history)) if self._stress_history else 0.0,
        }
```

### Data Sources
- Time series: Stress/strain over simulation
- Session history: Multiple rehabilitation sessions
- AMM: Long-term episodic memory

---

## 6. Multimodal Inconsistency (Measurement vs. Model Mismatch)

### Biological Analog
Sensory conflict → "something is wrong" alarm (similar to motion sickness mechanism).

### Digital Twin Signal
Discrepancy between real sensor data and model predictions.

### Implementation

```python
@dataclass
class MultimodalInconsistencySignal:
    """Signal 6: Measurement vs. model mismatch detection."""
    
    # Tolerance thresholds per modality
    mocap_tolerance_mm: float = 5.0
    imu_angle_tolerance_deg: float = 3.0
    imu_accel_tolerance_g: float = 0.2
    force_plate_tolerance_N: float = 50.0
    emg_correlation_threshold: float = 0.7
    
    def compute(
        self,
        model_state: MechanicalState,
        sensor_data: SensorData,
    ) -> float:
        """Compute multimodal inconsistency signal [0, 1]."""
        
        inconsistencies = []
        confidences = []  # Weight by sensor reliability
        
        # 1. Motion capture vs. model positions
        if sensor_data.mocap is not None:
            mocap_error = self._compute_mocap_error(model_state, sensor_data.mocap)
            inconsistencies.append(mocap_error / self.mocap_tolerance_mm)
            confidences.append(sensor_data.mocap.confidence)
        
        # 2. IMU vs. model orientation/acceleration
        if sensor_data.imu is not None:
            angle_error = abs(model_state.flexion_angle - sensor_data.imu.flexion_angle)
            inconsistencies.append(angle_error / self.imu_angle_tolerance_deg)
            confidences.append(sensor_data.imu.confidence)
            
            accel_error = np.linalg.norm(
                model_state.acceleration - sensor_data.imu.acceleration
            )
            inconsistencies.append(accel_error / (self.imu_accel_tolerance_g * 9.81))
            confidences.append(sensor_data.imu.confidence)
        
        # 3. Force plate vs. model ground reaction forces
        if sensor_data.force_plate is not None:
            force_error = np.linalg.norm(
                model_state.ground_reaction_force - sensor_data.force_plate.force
            )
            inconsistencies.append(force_error / self.force_plate_tolerance_N)
            confidences.append(sensor_data.force_plate.confidence)
        
        # 4. EMG vs. model muscle activations
        if sensor_data.emg is not None:
            emg_corr = self._compute_emg_correlation(model_state, sensor_data.emg)
            inconsistencies.append(1.0 - emg_corr)  # Low correlation = high signal
            confidences.append(sensor_data.emg.confidence)
        
        # Weighted combination
        if not inconsistencies:
            return 0.0
        
        weights = np.array(confidences) / sum(confidences)
        weighted_signal = sum(i * w for i, w in zip(inconsistencies, weights))
        
        return min(1.0, weighted_signal)
    
    def _compute_mocap_error(
        self,
        model: MechanicalState,
        mocap: MocapData,
    ) -> float:
        """RMSE between model and mocap marker positions."""
        errors = []
        for marker_name, model_pos in model.marker_positions.items():
            if marker_name in mocap.marker_positions:
                mocap_pos = mocap.marker_positions[marker_name]
                errors.append(np.linalg.norm(model_pos - mocap_pos))
        return np.mean(errors) if errors else 0.0
    
    def _compute_emg_correlation(
        self,
        model: MechanicalState,
        emg: EMGData,
    ) -> float:
        """Correlation between model muscle activations and EMG."""
        correlations = []
        for muscle, model_activation in model.muscle_activations.items():
            if muscle in emg.activations:
                corr = np.corrcoef(model_activation, emg.activations[muscle])[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
        return np.mean(correlations) if correlations else 0.5
```

### Data Sources
- Motion capture: Vicon, OptiTrack
- IMUs: Xsens, wearable sensors
- Force plates: Ground reaction forces
- EMG: Surface electromyography

---

## 7. Energetic/Computational Instability (Metabolic Analog)

### Biological Analog
Metabolic alarm when energy expenditure is unsustainable.

### Digital Twin Signal
Numerical instability, energy conservation violations, solver failures.

### Implementation

```python
@dataclass
class ComputationalInstabilitySignal:
    """Signal 7: Energetic/computational instability detection."""
    
    # Energy thresholds
    max_energy_change_ratio: float = 0.1    # Max 10% energy change per step
    max_kinetic_energy_J: float = 500.0     # Unrealistic energy levels
    
    # Numerical thresholds
    max_residual: float = 1e-4              # Solver convergence criterion
    max_condition_number: float = 1e8       # Matrix ill-conditioning
    max_iterations: int = 100               # Solver iteration limit
    
    def compute(
        self,
        current_state: MechanicalState,
        previous_state: MechanicalState,
        solver_info: SolverInfo,
    ) -> float:
        """Compute computational instability signal [0, 1]."""
        
        signals = []
        
        # 1. Energy conservation check
        energy_now = current_state.kinetic_energy + current_state.potential_energy
        energy_prev = previous_state.kinetic_energy + previous_state.potential_energy
        
        if energy_prev > 0:
            energy_ratio = abs(energy_now - energy_prev) / energy_prev
            signals.append(min(1.0, energy_ratio / self.max_energy_change_ratio))
        
        # 2. Absolute energy bounds
        if current_state.kinetic_energy > self.max_kinetic_energy_J:
            signals.append(
                (current_state.kinetic_energy - self.max_kinetic_energy_J) / 
                self.max_kinetic_energy_J
            )
        
        # 3. Solver convergence issues
        if solver_info.residual > self.max_residual:
            signals.append(
                np.log10(solver_info.residual / self.max_residual) / 4.0
            )
        
        # 4. Iteration count (approaching limit)
        if solver_info.iterations > self.max_iterations * 0.5:
            signals.append(
                (solver_info.iterations - self.max_iterations * 0.5) / 
                (self.max_iterations * 0.5)
            )
        
        # 5. Matrix conditioning
        if solver_info.condition_number > self.max_condition_number * 0.1:
            signals.append(
                np.log10(solver_info.condition_number / (self.max_condition_number * 0.1)) / 3.0
            )
        
        # 6. NaN/Inf detection (catastrophic)
        if solver_info.has_nan or solver_info.has_inf:
            return 1.0  # Maximum alarm
        
        return min(1.0, max(signals) if signals else 0.0)
```

### Data Sources
- Simulation state: Energy values
- Solver output: Residuals, iterations, condition numbers
- FEBio/OpenSim: Convergence logs

---

## Composite CNT Signal

### Integration of All Sources

```python
class CompositeCNTComputer:
    """Combines all 7 signal sources into final CNT."""
    
    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        activation: str = "softmax_weighted",  # or "max", "mean", "learned"
    ):
        # Signal sources
        self.overload = OverloadSignal()
        self.instability = InstabilitySignal()
        self.constraint = ConstraintViolationSignal()
        self.divergence = KinematicDivergenceSignal()
        self.accumulated = AccumulatedStressSignal()
        self.multimodal = MultimodalInconsistencySignal()
        self.computational = ComputationalInstabilitySignal()
        
        # Default weights (can be learned or patient-specific)
        self.weights = weights or {
            "overload": 0.20,
            "instability": 0.15,
            "constraint": 0.20,
            "divergence": 0.15,
            "accumulated": 0.10,
            "multimodal": 0.10,
            "computational": 0.10,
        }
        
        self.activation = activation
    
    def compute(
        self,
        current_state: MechanicalState,
        expected_state: MechanicalState,
        context: Context,
        history: List[MechanicalState],
        sensor_data: Optional[SensorData] = None,
        solver_info: Optional[SolverInfo] = None,
    ) -> CNTOutput:
        """Compute composite CNT from all signal sources."""
        
        # Compute individual signals
        signals = {
            "overload": self.overload.compute(current_state),
            "instability": self.instability.compute(current_state, history),
            "constraint": self.constraint.compute(current_state),
            "divergence": self.divergence.compute(current_state, expected_state, context),
            "accumulated": self.accumulated.compute(current_state, context.dt),
        }
        
        # Optional signals (if data available)
        if sensor_data is not None:
            signals["multimodal"] = self.multimodal.compute(current_state, sensor_data)
        
        if solver_info is not None and len(history) > 0:
            signals["computational"] = self.computational.compute(
                current_state, history[-1], solver_info
            )
        
        # Combine signals
        cnt_scalar = self._combine_signals(signals)
        
        # Determine dominant source for interpretability
        dominant_source = max(signals, key=signals.get)
        
        return CNTOutput(
            cnt_scalar=cnt_scalar,
            component_signals=signals,
            dominant_source=dominant_source,
            timestamp=current_state.time,
        )
    
    def _combine_signals(self, signals: Dict[str, float]) -> float:
        """Combine individual signals into composite CNT."""
        
        if self.activation == "max":
            # Take maximum (most severe signal dominates)
            return max(signals.values())
        
        elif self.activation == "mean":
            # Simple average
            return np.mean(list(signals.values()))
        
        elif self.activation == "weighted":
            # Weighted sum
            total = sum(
                signals.get(name, 0.0) * weight 
                for name, weight in self.weights.items()
            )
            return min(1.0, total)
        
        elif self.activation == "softmax_weighted":
            # Softmax weighting (amplifies strong signals)
            values = np.array([signals.get(name, 0.0) for name in self.weights])
            weights = np.array(list(self.weights.values()))
            
            # Temperature-scaled softmax over signal values
            temperature = 0.5
            exp_values = np.exp(values / temperature)
            softmax_weights = exp_values / exp_values.sum()
            
            # Combine base weights with signal-dependent weights
            combined_weights = 0.5 * weights + 0.5 * softmax_weights
            combined_weights /= combined_weights.sum()
            
            return float(np.dot(values, combined_weights))
        
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
```

---

## Signal Properties (Nociceptor-like Behavior)

Each signal can exhibit nociceptor-like properties:

### 1. Threshold Activation
```python
def apply_threshold(signal: float, threshold: float = 0.2) -> float:
    """Only fire above threshold (like nociceptor activation threshold)."""
    return max(0.0, signal - threshold) / (1.0 - threshold)
```

### 2. Sensitization
```python
class Sensitizer:
    """Reduce threshold after repeated activation (hyperalgesia)."""
    
    def __init__(self, base_threshold: float = 0.3, min_threshold: float = 0.1):
        self.base_threshold = base_threshold
        self.current_threshold = base_threshold
        self.min_threshold = min_threshold
    
    def update(self, signal: float):
        if signal > self.current_threshold:
            # Sensitize: reduce threshold
            self.current_threshold = max(
                self.min_threshold,
                self.current_threshold - 0.02 * (signal - self.current_threshold)
            )
        else:
            # Gradual recovery
            self.current_threshold = min(
                self.base_threshold,
                self.current_threshold + 0.005
            )
```

### 3. Adaptation
```python
class Adapter:
    """Reduce response to sustained stimulation (adaptation)."""
    
    def __init__(self, adaptation_rate: float = 0.1):
        self.adaptation_rate = adaptation_rate
        self._baseline = 0.0
    
    def adapt(self, signal: float) -> float:
        # Update baseline toward current signal
        self._baseline += self.adaptation_rate * (signal - self._baseline)
        
        # Return signal relative to adapted baseline
        return max(0.0, signal - self._baseline * 0.5)
```

---

## Configuration & Patient Personalization

```yaml
# config/cnt_signals.yaml

patient_profiles:
  default:
    weights:
      overload: 0.20
      instability: 0.15
      constraint: 0.20
      divergence: 0.15
      accumulated: 0.10
      multimodal: 0.10
      computational: 0.10
    
    thresholds:
      overload:
        max_compressive_force_N: 4500
        max_shear_force_N: 800
      instability:
        max_anterior_translation_mm: 8.0
      # ... etc
  
  acl_deficient:
    # More sensitive to instability
    weights:
      overload: 0.15
      instability: 0.25  # Increased
      constraint: 0.25   # Increased
      divergence: 0.15
      accumulated: 0.10
      multimodal: 0.05
      computational: 0.05
    
    thresholds:
      instability:
        max_anterior_translation_mm: 12.0  # Higher laxity expected
        max_jerk_deg_s3: 300.0  # More sensitive to jerks
  
  post_tka:  # Total knee arthroplasty
    weights:
      overload: 0.15
      instability: 0.10
      constraint: 0.30  # High - ROM limits important
      divergence: 0.20
      accumulated: 0.15
      multimodal: 0.05
      computational: 0.05
```

---

## Summary Table

| # | Signal | Biological Analog | Primary Data Source | Weight (Default) |
|---|--------|-------------------|---------------------|------------------|
| 1 | Overload | Nociceptor activation | Forces, pressures | 0.20 |
| 2 | Instability | Proprioceptive alarm | Kinematics, velocities | 0.15 |
| 3 | Constraint | End-range receptors | ROM, ligament strain | 0.20 |
| 4 | Divergence | Motor prediction error | Expected vs. actual | 0.15 |
| 5 | Accumulated | Cumulative microtrauma | Stress history | 0.10 |
| 6 | Multimodal | Sensory conflict | Sensor fusion | 0.10 |
| 7 | Computational | Metabolic alarm | Solver state | 0.10 |

---

*Document Version: 1.0*
*Last Updated: December 2024*

