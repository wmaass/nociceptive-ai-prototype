"""
OpenSim Nociceptor Provider

Extracts biomechanical signals from OpenSim simulations and maps them
to spatial nociceptor grids for computing Computational Nociceptive Traces (CNT).

This provider bridges the gap between:
- OpenSim musculoskeletal simulation outputs
- Anatomically-grounded spatial nociceptor activations

Supported data sources:
1. Pre-computed OpenSim analysis results (CSV/STO files)
2. Live OpenSim API (if opensim-core is installed)
3. Tensor CSV files (simplified format)

OpenSim Analyses Used:
- JointReaction: Joint capsule loading
- MuscleAnalysis: Muscle/tendon forces
- Kinematics: Joint angles for ligament strain computation
- Contact forces (if model supports it)
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from dkt.config import ScenarioConfig
from dkt.models import StressFrame
from dkt.providers.base import ProviderOutput, SimulationProvider

# Lazy import for spatial nociceptors to avoid circular import
# (nociceptive_prototype.dkt imports from dkt)
SPATIAL_NOCICEPTORS_AVAILABLE = None  # Will be set on first use
_spatial_nociceptors_module = None


def _load_spatial_nociceptors():
    """Lazy load spatial nociceptors module."""
    global SPATIAL_NOCICEPTORS_AVAILABLE, _spatial_nociceptors_module
    
    if SPATIAL_NOCICEPTORS_AVAILABLE is not None:
        return SPATIAL_NOCICEPTORS_AVAILABLE
    
    try:
        from nociceptive_prototype.nfm import spatial_nociceptors as sn
        _spatial_nociceptors_module = sn
        SPATIAL_NOCICEPTORS_AVAILABLE = True
    except Exception:
        _spatial_nociceptors_module = None
        SPATIAL_NOCICEPTORS_AVAILABLE = False
    
    return SPATIAL_NOCICEPTORS_AVAILABLE


def _get_knee_nociceptor_system():
    """Get KneeNociceptorSystem class (lazy loaded)."""
    if _load_spatial_nociceptors():
        return _spatial_nociceptors_module.KneeNociceptorSystem
    return None


def _get_structure_configs():
    """Get KNEE_STRUCTURE_CONFIGS (lazy loaded)."""
    if _load_spatial_nociceptors():
        return _spatial_nociceptors_module.KNEE_STRUCTURE_CONFIGS
    return None


def _process_to_result(raw_result, timestamp):
    """Process result wrapper (lazy loaded)."""
    if _load_spatial_nociceptors():
        return _spatial_nociceptors_module.process_to_result(raw_result, timestamp)
    return None


# ============================================================================
# Data Classes for OpenSim Outputs
# ============================================================================

@dataclass
class OpenSimFrame:
    """Raw biomechanical data from OpenSim for one time step."""
    
    time: float
    
    # Joint kinematics (degrees)
    knee_flexion: float = 0.0
    knee_adduction: float = 0.0
    knee_rotation: float = 0.0
    
    # Joint reaction forces (N) - from JointReaction analysis
    knee_force_x: float = 0.0
    knee_force_y: float = 0.0
    knee_force_z: float = 0.0
    knee_moment_x: float = 0.0
    knee_moment_y: float = 0.0
    knee_moment_z: float = 0.0
    
    # Muscle forces (N) - from MuscleAnalysis
    quadriceps_force: float = 0.0
    hamstrings_force: float = 0.0
    gastrocnemius_force: float = 0.0
    
    # Ligament strains (ratio, 0-1) - computed from kinematics
    acl_strain: float = 0.0
    pcl_strain: float = 0.0
    mcl_strain: float = 0.0
    lcl_strain: float = 0.0
    
    # Contact forces (N) - if model supports
    medial_contact_force: float = 0.0
    lateral_contact_force: float = 0.0
    patellofemoral_force: float = 0.0


@dataclass
class LigamentGeometry:
    """Ligament attachment points and properties."""
    
    name: str
    slack_length: float  # meters
    stiffness: float     # N per unit strain
    
    # Strain thresholds
    physiological_limit: float = 0.04   # 4% - normal range
    warning_threshold: float = 0.06     # 6% - elevated risk
    injury_threshold: float = 0.10      # 10% - injury likely
    failure_threshold: float = 0.15     # 15% - rupture


# Default ligament properties (from biomechanics literature)
LIGAMENT_PROPERTIES = {
    'acl': LigamentGeometry('ACL', slack_length=0.030, stiffness=5000),
    'pcl': LigamentGeometry('PCL', slack_length=0.038, stiffness=6000),
    'mcl': LigamentGeometry('MCL', slack_length=0.080, stiffness=3000),
    'lcl': LigamentGeometry('LCL', slack_length=0.060, stiffness=2500),
}


# ============================================================================
# OpenSim Data Extractors
# ============================================================================

class OpenSimDataExtractor:
    """
    Extract nociceptor-relevant signals from OpenSim outputs.
    
    Supports multiple input formats:
    - Tensor CSV (simplified, scenario-based)
    - OpenSim STO files
    - Direct OpenSim API (if available)
    """
    
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else None
        self._cache: Dict[str, List[OpenSimFrame]] = {}
    
    def load_tensor_csv(self, filepath: Path) -> List[OpenSimFrame]:
        """
        Load from tensor CSV format (simplified output format).
        
        Expected columns: time, stress, strain, shear
        (maps to basic mechanical state)
        """
        frames = []
        
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                time = float(row.get('time', 0))
                stress = float(row.get('stress', 0))
                strain = float(row.get('strain', 0))
                shear = float(row.get('shear', 0))
                
                # Map basic mechanical values to OpenSim frame
                # This is a simplified mapping; real OpenSim would have more detail
                frame = self._basic_to_opensim_frame(time, stress, strain, shear)
                frames.append(frame)
        
        return frames
    
    def load_opensim_sto(self, filepath: Path) -> List[OpenSimFrame]:
        """
        Load from OpenSim STO (Storage) file format.
        
        STO files contain time-series data from OpenSim analyses.
        """
        frames = []
        
        # Parse STO header and data
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Find header line (after metadata)
        header_idx = 0
        for i, line in enumerate(lines):
            if line.startswith('time') or line.startswith('Time'):
                header_idx = i
                break
            if line.strip() == 'endheader':
                header_idx = i + 1
                break
        
        # Parse data
        headers = lines[header_idx].strip().split('\t')
        for line in lines[header_idx + 1:]:
            if not line.strip():
                continue
            values = line.strip().split('\t')
            row = {h: float(v) for h, v in zip(headers, values)}
            frame = self._sto_row_to_opensim_frame(row)
            frames.append(frame)
        
        return frames
    
    def _basic_to_opensim_frame(
        self, 
        time: float, 
        stress: float, 
        strain: float, 
        shear: float,
    ) -> OpenSimFrame:
        """
        Convert basic mechanical values to full OpenSimFrame.
        
        Uses physiological scaling to estimate individual component values.
        """
        # Scale factors based on typical ranges
        force_scale = 3000  # N (3x body weight)
        angle_scale = 60    # degrees (flexion range)
        
        # Estimate knee flexion from time (assuming gait cycle)
        phase = (time % 1.0) * 2 * math.pi
        knee_flexion = 20 + 40 * (0.5 + 0.5 * math.sin(phase))  # 20-60 degrees
        
        # Estimate joint forces from stress
        force_magnitude = stress * force_scale
        knee_force_z = -force_magnitude  # Axial (compression)
        knee_force_x = shear * force_scale * 0.3  # Anterior-posterior
        knee_force_y = shear * force_scale * 0.2  # Medial-lateral
        
        # Estimate ligament strains
        # ACL strain increases with extension and anterior translation
        acl_strain = max(0, strain * 0.15 + (60 - knee_flexion) / 400)
        pcl_strain = max(0, strain * 0.12 + knee_flexion / 600)
        mcl_strain = max(0, strain * 0.10 + abs(shear) * 0.1)
        lcl_strain = max(0, strain * 0.08 + abs(shear) * 0.08)
        
        # Estimate contact forces
        medial_contact = force_magnitude * 0.6  # Typically medial > lateral
        lateral_contact = force_magnitude * 0.4
        patellofemoral = force_magnitude * 0.3 * (knee_flexion / 60)
        
        return OpenSimFrame(
            time=time,
            knee_flexion=knee_flexion,
            knee_force_x=knee_force_x,
            knee_force_y=knee_force_y,
            knee_force_z=knee_force_z,
            acl_strain=acl_strain,
            pcl_strain=pcl_strain,
            mcl_strain=mcl_strain,
            lcl_strain=lcl_strain,
            medial_contact_force=medial_contact,
            lateral_contact_force=lateral_contact,
            patellofemoral_force=patellofemoral,
        )
    
    def _sto_row_to_opensim_frame(self, row: Dict[str, float]) -> OpenSimFrame:
        """Convert STO file row to OpenSimFrame."""
        
        # Map common OpenSim column names
        return OpenSimFrame(
            time=row.get('time', row.get('Time', 0)),
            knee_flexion=row.get('knee_angle_r', row.get('knee_flexion_r', 0)),
            knee_adduction=row.get('knee_adduction_r', 0),
            knee_rotation=row.get('knee_rotation_r', 0),
            knee_force_x=row.get('knee_r_on_tibia_r_in_tibia_r_fx', 0),
            knee_force_y=row.get('knee_r_on_tibia_r_in_tibia_r_fy', 0),
            knee_force_z=row.get('knee_r_on_tibia_r_in_tibia_r_fz', 0),
            knee_moment_x=row.get('knee_r_on_tibia_r_in_tibia_r_mx', 0),
            knee_moment_y=row.get('knee_r_on_tibia_r_in_tibia_r_my', 0),
            knee_moment_z=row.get('knee_r_on_tibia_r_in_tibia_r_mz', 0),
            # Muscle forces would come from MuscleAnalysis output
            quadriceps_force=row.get('vas_med_r', 0) + row.get('vas_lat_r', 0) + row.get('vas_int_r', 0) + row.get('rect_fem_r', 0),
            hamstrings_force=row.get('bifemlh_r', 0) + row.get('bifemsh_r', 0) + row.get('semimem_r', 0) + row.get('semiten_r', 0),
            gastrocnemius_force=row.get('med_gas_r', 0) + row.get('lat_gas_r', 0),
        )


# ============================================================================
# OpenSim to Nociceptor Mapper
# ============================================================================

class OpenSimToNociceptorMapper:
    """
    Map OpenSim outputs to spatial nociceptor grid inputs.
    
    Converts biomechanical quantities to stress fields for each
    anatomical structure's nociceptor grid.
    """
    
    # Normalization constants (based on physiological ranges)
    NORMS = {
        'joint_force': 3000,       # N - approximately 4x body weight
        'joint_moment': 150,       # Nm
        'flexion_angle': 140,      # degrees (max flexion)
        'ligament_strain': 0.15,   # 15% (failure threshold)
        'contact_pressure': 5e6,   # Pa (5 MPa)
        'muscle_force': 2000,      # N (large muscles)
    }
    
    # Fallback grid shapes if KNEE_STRUCTURE_CONFIGS not available
    DEFAULT_SHAPES = {
        'capsule': (32, 24),
        'fat_pad': (16, 16, 8),
        'acl': (16, 4),
        'pcl': (16, 4),
        'mcl': (24, 4),
        'lcl': (20, 3),
        'subchondral_medial': (16, 16),
        'subchondral_lateral': (16, 16),
        'periosteum_femur': (32, 8),
        'periosteum_tibia': (32, 8),
    }
    
    def __init__(self, configs: Dict = None):
        if configs is not None:
            self.configs = configs
        else:
            # Try to get from spatial nociceptors module
            loaded_configs = _get_structure_configs()
            if loaded_configs is not None:
                self.configs = loaded_configs
            else:
                # Use fallback - create minimal config-like objects
                self.configs = {
                    name: type('Config', (), {'grid_shape': shape})()
                    for name, shape in self.DEFAULT_SHAPES.items()
                }
    
    def map_to_stress_fields(self, frame: OpenSimFrame) -> Dict[str, np.ndarray]:
        """
        Convert OpenSimFrame to stress field arrays for each structure.
        
        Returns dict of structure_name -> stress field array
        """
        fields = {}
        
        # Joint capsule: joint reaction forces create capsule stretch
        fields['capsule'] = self._map_capsule(frame)
        
        # Fat pad: compression from flexion and patellofemoral loading
        fields['fat_pad'] = self._map_fat_pad(frame)
        
        # Ligaments: strain fields along length
        fields['acl'] = self._map_ligament(frame.acl_strain, 'acl')
        fields['pcl'] = self._map_ligament(frame.pcl_strain, 'pcl')
        fields['mcl'] = self._map_ligament(frame.mcl_strain, 'mcl')
        fields['lcl'] = self._map_ligament(frame.lcl_strain, 'lcl')
        
        # Subchondral bone: contact pressure distribution
        fields['subchondral_medial'] = self._map_subchondral(
            frame.medial_contact_force, 'medial'
        )
        fields['subchondral_lateral'] = self._map_subchondral(
            frame.lateral_contact_force, 'lateral'
        )
        
        # Periosteum: bone loading from joint forces
        fields['periosteum_femur'] = self._map_periosteum(frame, 'femur')
        fields['periosteum_tibia'] = self._map_periosteum(frame, 'tibia')
        
        return fields
    
    def _map_capsule(self, frame: OpenSimFrame) -> np.ndarray:
        """
        Map joint forces to capsule stress field.
        
        Capsule is stretched by:
        - Compression forces (z-axis)
        - Shear forces (x, y axes)
        - Extreme flexion/extension
        """
        config = self.configs['capsule']
        H, W = config.grid_shape
        
        # Create coordinate grids
        y = np.linspace(-1, 1, H)
        x = np.linspace(-1, 1, W)
        xx, yy = np.meshgrid(x, y)
        
        # Base stress from force magnitude
        force_mag = math.sqrt(
            frame.knee_force_x**2 + 
            frame.knee_force_y**2 + 
            frame.knee_force_z**2
        )
        base_stress = force_mag / self.NORMS['joint_force']
        
        # Spatial distribution: anterior and posterior regions more stressed
        anterior_posterior = np.exp(-yy**2 / 0.5)
        
        # Shear creates lateral stress
        shear_factor = abs(frame.knee_force_x) / self.NORMS['joint_force']
        lateral_stress = shear_factor * np.exp(-xx**2 / 0.3)
        
        # Combine
        stress = base_stress * anterior_posterior + 0.3 * lateral_stress
        
        # Add flexion-dependent stretch (extreme flexion stretches posterior capsule)
        if frame.knee_flexion > 90:
            posterior_stretch = (frame.knee_flexion - 90) / 50
            stress[H//2:, :] += posterior_stretch * 0.2
        
        return np.clip(stress, 0, 1)
    
    def _map_fat_pad(self, frame: OpenSimFrame) -> np.ndarray:
        """
        Map patellofemoral loading and flexion to fat pad compression.
        
        Fat pad (Hoffa's) is compressed by:
        - High flexion angles (impingement)
        - Patellofemoral forces
        """
        config = self.configs['fat_pad']
        D, H, W = config.grid_shape
        
        # Base compression from patellofemoral force
        pf_stress = frame.patellofemoral_force / self.NORMS['joint_force']
        
        # Flexion-dependent impingement (worse at high flexion)
        flexion_factor = max(0, (frame.knee_flexion - 60) / 80)
        
        # 3D distribution: concentrated in posterior-inferior region
        d = np.linspace(-1, 1, D)
        h = np.linspace(-1, 1, H)
        w = np.linspace(-1, 1, W)
        dd, hh, ww = np.meshgrid(d, h, w, indexing='ij')
        
        # Hot spot in posterior region
        spatial = np.exp(-(dd**2 + (hh + 0.3)**2 + ww**2) / 0.5)
        
        # Combine
        stress = (pf_stress + flexion_factor * 0.4) * spatial + pf_stress * 0.2
        
        return np.clip(stress, 0, 1)
    
    def _map_ligament(self, strain: float, ligament: str) -> np.ndarray:
        """
        Map ligament strain to stress field along ligament length.
        
        Strain is typically not uniform - higher near insertions.
        """
        config = self.configs[ligament]
        H, W = config.grid_shape
        
        # Normalize strain
        normalized = strain / self.NORMS['ligament_strain']
        
        # Gradient along length (y-axis = ligament length)
        y = np.linspace(0, 1, H)
        x = np.linspace(-1, 1, W)
        yy, xx = np.meshgrid(y, x, indexing='ij')
        
        # Higher strain near insertions (ends)
        insertion_factor = 1 + 0.3 * (1 - np.cos(yy * np.pi))
        
        # Central core has highest strain
        width_factor = np.exp(-xx**2 / 0.5)
        
        stress = normalized * insertion_factor * width_factor
        
        return np.clip(stress, 0, 1)
    
    def _map_subchondral(self, contact_force: float, compartment: str) -> np.ndarray:
        """
        Map contact force to subchondral bone pressure distribution.
        
        Approximates contact pressure distribution on tibial plateau.
        """
        config = self.configs[f'subchondral_{compartment}']
        H, W = config.grid_shape
        
        # Normalize force
        normalized = contact_force / self.NORMS['joint_force']
        
        # Contact typically posterior-central
        y = np.linspace(-1, 1, H)
        x = np.linspace(-1, 1, W)
        yy, xx = np.meshgrid(y, x)
        
        # Contact patch (Gaussian-like)
        if compartment == 'medial':
            center_x, center_y = -0.2, 0.2  # Posterior-medial
        else:
            center_x, center_y = 0.2, 0.1   # More central
        
        dist = (xx - center_x)**2 + (yy - center_y)**2
        contact_distribution = np.exp(-dist / 0.4)
        
        stress = normalized * contact_distribution
        
        return np.clip(stress, 0, 1)
    
    def _map_periosteum(self, frame: OpenSimFrame, bone: str) -> np.ndarray:
        """
        Map bone loading to periosteum stress.
        
        Periosteum is stressed by bending and torsion.
        """
        config = self.configs[f'periosteum_{bone}']
        H, W = config.grid_shape
        
        # Base stress from joint reaction
        force_mag = math.sqrt(
            frame.knee_force_x**2 + 
            frame.knee_force_y**2 + 
            frame.knee_force_z**2
        )
        normalized = force_mag / self.NORMS['joint_force']
        
        # Bending stress is higher near joint
        y = np.linspace(0, 1, H)
        x = np.linspace(-1, 1, W)
        yy, xx = np.meshgrid(y, x, indexing='ij')
        
        # Proximal (near joint) has higher stress
        if bone == 'tibia':
            proximity = np.exp(-yy * 2)  # High at top (proximal tibia)
        else:
            proximity = np.exp(-(1 - yy) * 2)  # High at bottom (distal femur)
        
        # Circumferential distribution (wrapped cylinder)
        circumferential = 0.8 + 0.2 * np.cos(xx * np.pi)
        
        stress = normalized * proximity * circumferential * 0.3
        
        return np.clip(stress, 0, 1)


# ============================================================================
# OpenSim Nociceptor Provider
# ============================================================================

class OpenSimNociceptorProvider(SimulationProvider):
    """
    OpenSim provider that extracts nociceptor-relevant signals and
    computes spatial nociceptor activations.
    
    Combines traditional DKT output (StressFrames) with spatial nociceptor
    system for anatomically-grounded CNT computation.
    """
    
    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        use_spatial: bool = True,
    ):
        self.data_dir = Path(data_dir) if data_dir else None
        self._use_spatial_requested = use_spatial
        
        self.extractor = OpenSimDataExtractor(self.data_dir)
        self.mapper = OpenSimToNociceptorMapper()
        
        # Lazy initialization of nociceptor system
        self._nociceptor_system = None
        self._spatial_checked = False
    
    @property
    def use_spatial(self) -> bool:
        """Check if spatial nociceptors are available and requested."""
        if not self._use_spatial_requested:
            return False
        return _load_spatial_nociceptors()
    
    @property
    def nociceptor_system(self):
        """Lazy load nociceptor system."""
        if not self._spatial_checked:
            self._spatial_checked = True
            if self.use_spatial:
                KneeNociceptorSystem = _get_knee_nociceptor_system()
                if KneeNociceptorSystem is not None:
                    self._nociceptor_system = KneeNociceptorSystem()
        return self._nociceptor_system
    
    def generate(
        self,
        config: ScenarioConfig,
        *,
        steps: int,
        duration_s: float,
        seed: int | None = None,
        patient_id: str | None = None,
    ) -> ProviderOutput:
        """
        Generate stress frames and nociceptor activations.
        
        1. Load or simulate OpenSim data
        2. Map to spatial nociceptor grids
        3. Compute CNT from nociceptor system
        4. Return both traditional and spatial outputs
        """
        # Try to load pre-computed data
        opensim_frames = self._load_opensim_data(config.name, steps, duration_s)
        
        if opensim_frames is None:
            # Fall back to synthetic generation
            opensim_frames = self._generate_synthetic(config, steps, duration_s, seed)
        
        # Convert to StressFrames and compute nociceptor activations
        stress_frames = []
        nociceptor_results = []
        
        for frame in opensim_frames:
            # Traditional stress frame
            sf = self._to_stress_frame(frame)
            stress_frames.append(sf)
            
            # Spatial nociceptor processing
            if self.use_spatial and self.nociceptor_system is not None:
                stress_fields = self.mapper.map_to_stress_fields(frame)
                raw_result = self.nociceptor_system.process(stress_fields)
                nociceptor_result = _process_to_result(raw_result, timestamp=frame.time)
                if nociceptor_result is not None:
                    nociceptor_results.append(nociceptor_result)
        
        # Build context
        context = {
            'provider': 'opensim_nociceptor',
            'spatial_enabled': self.use_spatial,
            'n_frames': len(stress_frames),
        }
        
        if nociceptor_results:
            cnts = [r.cnt for r in nociceptor_results]
            context['cnt_mean'] = float(np.mean(cnts))
            context['cnt_max'] = float(np.max(cnts))
            context['cnt_min'] = float(np.min(cnts))
            
            # Serialize nociceptor results
            context['nociceptor_results'] = [r.to_dict() for r in nociceptor_results]
        
        return ProviderOutput(frames=stress_frames, context=context)
    
    def _load_opensim_data(
        self,
        scenario: str,
        steps: int,
        duration_s: float,
    ) -> Optional[List[OpenSimFrame]]:
        """Try to load pre-computed OpenSim data."""
        
        if self.data_dir is None:
            return None
        
        # Check for tensor CSV
        csv_path = self.data_dir / 'opensim_outputs' / f'{scenario}_tensor.csv'
        if csv_path.exists():
            frames = self.extractor.load_tensor_csv(csv_path)
            # Resample to requested steps if needed
            if len(frames) != steps:
                frames = self._resample_frames(frames, steps, duration_s)
            return frames
        
        # Check for STO file
        sto_path = self.data_dir / 'opensim_outputs' / f'{scenario}_joint_reaction.sto'
        if sto_path.exists():
            frames = self.extractor.load_opensim_sto(sto_path)
            if len(frames) != steps:
                frames = self._resample_frames(frames, steps, duration_s)
            return frames
        
        return None
    
    def _generate_synthetic(
        self,
        config: ScenarioConfig,
        steps: int,
        duration_s: float,
        seed: int | None,
    ) -> List[OpenSimFrame]:
        """Generate synthetic OpenSim-like data based on scenario config."""
        
        np.random.seed(seed)
        frames = []
        
        # Use config parameters to scale scenario
        load_factor = getattr(config, 'load_factor', 1.0)
        instability = getattr(config, 'instability', 0.1)
        
        for idx in range(steps):
            t = (idx / (steps - 1)) * duration_s if steps > 1 else 0.0
            
            # Gait cycle phase
            phase = (t % 1.0) * 2 * np.pi
            
            # Knee flexion (typical gait pattern)
            flexion = 20 + 40 * (0.5 + 0.5 * np.sin(phase))
            
            # Joint forces (peak at stance phase, scaled by load_factor)
            stance_factor = 0.6 + 0.4 * np.sin(phase + np.pi/4)
            force_base = config.stress_base * 3000 * stance_factor * load_factor
            
            # Shear forces (increased by instability)
            shear_x = force_base * (0.1 + 0.3 * instability) * np.sin(phase)
            shear_y = force_base * (0.05 + 0.2 * instability)
            
            # Scenario-specific ligament strains
            if 'acl' in config.name.lower():
                # ACL deficient: high ACL strain, compensatory MCL stress
                acl_strain = 0.08 + 0.06 * stance_factor + instability * 0.1
                pcl_strain = 0.03 + 0.02 * stance_factor
                mcl_strain = 0.05 + 0.03 * stance_factor  # Compensatory
                lcl_strain = 0.02 + 0.01 * stance_factor
            elif 'meniscus' in config.name.lower():
                # Meniscus overload: high contact forces, moderate strains
                acl_strain = 0.025 + 0.015 * stance_factor
                pcl_strain = 0.025 + 0.015 * stance_factor
                mcl_strain = 0.025 + 0.015 * stance_factor
                lcl_strain = 0.015 + 0.01 * stance_factor
                force_base *= 1.4  # Significantly higher contact forces
            else:
                # Normal: low, physiological strains
                acl_strain = 0.02 + 0.015 * stance_factor
                pcl_strain = 0.015 + 0.01 * stance_factor
                mcl_strain = 0.015 + 0.01 * stance_factor
                lcl_strain = 0.01 + 0.005 * stance_factor
            
            # Add noise
            noise_scale = 0.1 * instability + 0.02
            acl_strain += np.random.normal(0, noise_scale * acl_strain)
            mcl_strain += np.random.normal(0, noise_scale * mcl_strain)
            
            # Contact forces (medial dominant in normal, more so in meniscus overload)
            if 'meniscus' in config.name.lower():
                medial_ratio = 0.75  # Heavy medial loading
            else:
                medial_ratio = 0.55 + 0.1 * instability
            
            frame = OpenSimFrame(
                time=t,
                knee_flexion=flexion + np.random.normal(0, 2 + 3 * instability),
                knee_force_x=shear_x,
                knee_force_y=shear_y,
                knee_force_z=-force_base,
                acl_strain=max(0, acl_strain),
                pcl_strain=max(0, pcl_strain),
                mcl_strain=max(0, mcl_strain),
                lcl_strain=max(0, lcl_strain),
                medial_contact_force=force_base * medial_ratio,
                lateral_contact_force=force_base * (1 - medial_ratio),
                patellofemoral_force=force_base * 0.3 * (flexion / 60) * load_factor,
            )
            frames.append(frame)
        
        return frames
    
    def _resample_frames(
        self,
        frames: List[OpenSimFrame],
        target_steps: int,
        duration_s: float,
    ) -> List[OpenSimFrame]:
        """Resample frames to target number of steps."""
        
        if len(frames) == target_steps:
            return frames
        
        # Linear interpolation
        orig_times = np.array([f.time for f in frames])
        target_times = np.linspace(0, duration_s, target_steps)
        
        resampled = []
        for t in target_times:
            # Find nearest frames
            idx = np.searchsorted(orig_times, t)
            if idx == 0:
                resampled.append(frames[0])
            elif idx >= len(frames):
                resampled.append(frames[-1])
            else:
                # Interpolate
                f0, f1 = frames[idx - 1], frames[idx]
                alpha = (t - f0.time) / (f1.time - f0.time) if f1.time != f0.time else 0
                
                interp = OpenSimFrame(
                    time=t,
                    knee_flexion=f0.knee_flexion + alpha * (f1.knee_flexion - f0.knee_flexion),
                    knee_force_x=f0.knee_force_x + alpha * (f1.knee_force_x - f0.knee_force_x),
                    knee_force_y=f0.knee_force_y + alpha * (f1.knee_force_y - f0.knee_force_y),
                    knee_force_z=f0.knee_force_z + alpha * (f1.knee_force_z - f0.knee_force_z),
                    acl_strain=f0.acl_strain + alpha * (f1.acl_strain - f0.acl_strain),
                    pcl_strain=f0.pcl_strain + alpha * (f1.pcl_strain - f0.pcl_strain),
                    mcl_strain=f0.mcl_strain + alpha * (f1.mcl_strain - f0.mcl_strain),
                    lcl_strain=f0.lcl_strain + alpha * (f1.lcl_strain - f0.lcl_strain),
                    medial_contact_force=f0.medial_contact_force + alpha * (f1.medial_contact_force - f0.medial_contact_force),
                    lateral_contact_force=f0.lateral_contact_force + alpha * (f1.lateral_contact_force - f0.lateral_contact_force),
                    patellofemoral_force=f0.patellofemoral_force + alpha * (f1.patellofemoral_force - f0.patellofemoral_force),
                )
                resampled.append(interp)
        
        return resampled
    
    def _to_stress_frame(self, frame: OpenSimFrame) -> StressFrame:
        """Convert OpenSimFrame to traditional StressFrame."""
        
        # Aggregate to single stress/strain/shear values
        force_mag = math.sqrt(
            frame.knee_force_x**2 + 
            frame.knee_force_y**2 + 
            frame.knee_force_z**2
        )
        
        stress = force_mag / 3000  # Normalize to ~body weight multiples
        strain = max(frame.acl_strain, frame.pcl_strain, frame.mcl_strain, frame.lcl_strain)
        shear = abs(frame.knee_force_x) / 3000
        
        return StressFrame(
            time=round(frame.time, 4),
            stress=max(0, min(1, stress)),
            strain=max(0, min(1, strain / 0.15)),  # Normalize to failure threshold
            shear=max(0, min(1, shear)),
        )

