"""
Spatial Nociceptor Architecture for Digital Knee Twin

This module implements anatomically-grounded spatial nociceptor grids
that map to innervated knee structures. Each structure has a population
of nociceptors distributed across its geometry.

Structures modeled:
- Joint capsule (2D surface)
- Fat pad / Hoffa's (3D volume)
- Ligaments: ACL, PCL, MCL, LCL (elongated 2D)
- Subchondral bone (2D surfaces)
- Periosteum (2D surfaces)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# Check if torch is available
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class StructureConfig:
    """Configuration for a nociceptor grid structure."""
    
    name: str
    grid_shape: Tuple[int, ...]         # 2D: (H, W) or 3D: (D, H, W)
    n_input_channels: int               # Number of input signals
    threshold_range: Tuple[float, float]
    sensitivity_range: Tuple[float, float]
    weight_in_cnt: float                # Contribution to total CNT
    innervation_density: str            # 'dense', 'moderate', 'sparse'
    opensim_proxy: str                  # OpenSim output to use as input
    description: str = ""


# Configuration for all innervated knee structures
# Thresholds are set so that ~0.3-0.5 stress starts to trigger activation
# (representing the transition from physiological to pathological loading)
KNEE_STRUCTURE_CONFIGS: Dict[str, StructureConfig] = {
    # Joint capsule - dense innervation, 2D surface wrapped around joint
    'capsule': StructureConfig(
        name='Joint Capsule',
        grid_shape=(32, 24),
        n_input_channels=3,             # force_x, force_y, force_z
        threshold_range=(0.05, 0.15),   # Low threshold (very sensitive)
        sensitivity_range=(2.0, 4.0),
        weight_in_cnt=0.25,
        innervation_density='dense',
        opensim_proxy='joint_reaction_force',
        description='Highly innervated bag surrounding the joint',
    ),
    
    # Fat pad (Hoffa's) - very dense innervation, 3D volume
    'fat_pad': StructureConfig(
        name="Hoffa's Fat Pad",
        grid_shape=(16, 16, 8),         # 3D grid
        n_input_channels=2,             # compression, shear
        threshold_range=(0.03, 0.10),   # Very sensitive (lowest threshold)
        sensitivity_range=(3.0, 5.0),
        weight_in_cnt=0.25,
        innervation_density='dense',
        opensim_proxy='patellofemoral_force',
        description='Highly sensitive fat pad behind patellar tendon',
    ),
    
    # ACL - moderate innervation, elongated
    'acl': StructureConfig(
        name='Anterior Cruciate Ligament',
        grid_shape=(16, 4),             # Long, narrow
        n_input_channels=2,             # longitudinal_strain, shear
        threshold_range=(0.10, 0.30),   # Ligaments activate at strain >~0.04
        sensitivity_range=(1.5, 3.0),
        weight_in_cnt=0.08,
        innervation_density='moderate',
        opensim_proxy='acl_strain',
        description='Primary knee stabilizer, ~30mm long',
    ),
    
    # PCL
    'pcl': StructureConfig(
        name='Posterior Cruciate Ligament',
        grid_shape=(16, 4),
        n_input_channels=2,
        threshold_range=(0.10, 0.30),
        sensitivity_range=(1.5, 3.0),
        weight_in_cnt=0.05,
        innervation_density='moderate',
        opensim_proxy='pcl_strain',
        description='Posterior knee stabilizer',
    ),
    
    # MCL
    'mcl': StructureConfig(
        name='Medial Collateral Ligament',
        grid_shape=(24, 4),             # Longer than ACL
        n_input_channels=2,
        threshold_range=(0.08, 0.25),   # Slightly more sensitive than ACL
        sensitivity_range=(2.0, 3.5),
        weight_in_cnt=0.08,
        innervation_density='moderate',
        opensim_proxy='mcl_strain',
        description='Medial knee stabilizer, ~80mm long',
    ),
    
    # LCL
    'lcl': StructureConfig(
        name='Lateral Collateral Ligament',
        grid_shape=(20, 3),
        n_input_channels=2,
        threshold_range=(0.12, 0.35),   # Less sensitive (sparse innervation)
        sensitivity_range=(1.0, 2.5),
        weight_in_cnt=0.04,
        innervation_density='sparse',
        opensim_proxy='lcl_strain',
        description='Lateral knee stabilizer',
    ),
    
    # Subchondral bone - medial tibial plateau
    'subchondral_medial': StructureConfig(
        name='Subchondral Bone (Medial)',
        grid_shape=(16, 16),
        n_input_channels=2,             # pressure, von_mises
        threshold_range=(0.15, 0.40),   # Higher threshold (bone is less sensitive)
        sensitivity_range=(1.0, 2.0),
        weight_in_cnt=0.10,
        innervation_density='moderate',
        opensim_proxy='contact_pressure_medial',
        description='Bone under medial tibial cartilage',
    ),
    
    # Subchondral bone - lateral tibial plateau
    'subchondral_lateral': StructureConfig(
        name='Subchondral Bone (Lateral)',
        grid_shape=(16, 16),
        n_input_channels=2,
        threshold_range=(0.15, 0.40),
        sensitivity_range=(1.0, 2.0),
        weight_in_cnt=0.10,
        innervation_density='moderate',
        opensim_proxy='contact_pressure_lateral',
        description='Bone under lateral tibial cartilage',
    ),
    
    # Periosteum - femur
    'periosteum_femur': StructureConfig(
        name='Periosteum (Femur)',
        grid_shape=(32, 8),             # Unwrapped cylinder
        n_input_channels=2,             # surface_strain, bending
        threshold_range=(0.10, 0.30),
        sensitivity_range=(1.5, 2.5),
        weight_in_cnt=0.025,
        innervation_density='moderate',
        opensim_proxy='femur_load',
        description='Bone membrane covering distal femur',
    ),
    
    # Periosteum - tibia
    'periosteum_tibia': StructureConfig(
        name='Periosteum (Tibia)',
        grid_shape=(32, 8),
        n_input_channels=2,
        threshold_range=(0.10, 0.30),
        sensitivity_range=(1.5, 2.5),
        weight_in_cnt=0.025,
        innervation_density='moderate',
        opensim_proxy='tibia_load',
        description='Bone membrane covering proximal tibia',
    ),
}


# ============================================================================
# NumPy Implementation (No PyTorch Required)
# ============================================================================

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 
                    1 / (1 + np.exp(-x)), 
                    np.exp(x) / (1 + np.exp(x)))


def relu(x: np.ndarray) -> np.ndarray:
    """ReLU activation."""
    return np.maximum(0, x)


class NociceptorGrid2D:
    """
    2D spatial nociceptor grid for surface structures.
    
    NumPy implementation (no PyTorch required).
    """
    
    def __init__(self, config: StructureConfig):
        self.config = config
        self.H, self.W = config.grid_shape
        self.n_nociceptors = self.H * self.W
        
        # Initialize spatially varying thresholds
        self.thresholds = self._init_thresholds()
        
        # Initialize spatially varying sensitivities
        self.sensitivities = self._init_sensitivities()
        
        # Lateral connection kernel (3x3 averaging)
        self.lateral_kernel = np.array([
            [0.05, 0.1, 0.05],
            [0.1,  0.0, 0.1],
            [0.05, 0.1, 0.05],
        ])
        
    def _init_thresholds(self) -> np.ndarray:
        """Initialize spatially varying thresholds (center more sensitive)."""
        y = np.linspace(-1, 1, self.H)
        x = np.linspace(-1, 1, self.W)
        xx, yy = np.meshgrid(x, y)
        
        # Distance from center (normalized)
        dist = np.sqrt(xx**2 + yy**2) / np.sqrt(2)
        
        # Lower threshold at center, higher at edges
        t_min, t_max = self.config.threshold_range
        thresholds = t_min + dist * (t_max - t_min)
        
        return thresholds
    
    def _init_sensitivities(self) -> np.ndarray:
        """Initialize sensitivities based on innervation density."""
        s_min, s_max = self.config.sensitivity_range
        
        if self.config.innervation_density == 'dense':
            # High uniform sensitivity
            base = np.ones((self.H, self.W)) * s_max
        elif self.config.innervation_density == 'sparse':
            # Lower, more variable sensitivity
            base = np.ones((self.H, self.W)) * s_min
            base += np.random.rand(self.H, self.W) * (s_max - s_min) * 0.5
        else:  # moderate
            base = np.ones((self.H, self.W)) * (s_min + s_max) / 2
            
        return base
    
    def _apply_lateral(self, activation: np.ndarray) -> np.ndarray:
        """Apply lateral connections (spatial summation)."""
        from scipy import ndimage
        return ndimage.convolve(activation, self.lateral_kernel, mode='constant')
    
    def process(self, stress_field: np.ndarray) -> Dict:
        """
        Process a 2D stress field through the nociceptor grid.
        
        Args:
            stress_field: (H, W) or (channels, H, W) stress values
            
        Returns:
            Dict with activation map and statistics
        """
        # Handle multi-channel input
        if stress_field.ndim == 3:
            # Average across channels or use magnitude
            stimulus = np.mean(stress_field, axis=0)
        else:
            stimulus = stress_field
        
        # Resize if needed
        if stimulus.shape != (self.H, self.W):
            from scipy.ndimage import zoom
            zoom_factors = (self.H / stimulus.shape[0], self.W / stimulus.shape[1])
            stimulus = zoom(stimulus, zoom_factors, order=1)
        
        # Normalize using absolute physiological ranges (not per-frame)
        # This preserves magnitude information across frames
        # Stress fields are already in [0, 1] range from mapper, but clamp to be safe
        stimulus = np.clip(stimulus, 0, 1)
        
        # Apply thresholds
        excess = stimulus - self.thresholds
        
        # Nociceptor activation (threshold + sensitivity)
        # Use ReLU for thresholding, then scale by sensitivity
        # Saturate at 1.0 using tanh-like soft saturation (not sigmoid which has 0.5 baseline)
        activation = relu(excess) * self.sensitivities
        # Soft saturation: 1 - exp(-x) goes from 0 to 1
        activation = 1.0 - np.exp(-activation)
        
        # Lateral effects (spatial summation)
        try:
            lateral = self._apply_lateral(activation)
            activation = activation + 0.2 * relu(lateral)
        except ImportError:
            pass  # scipy not available
        
        activation = np.clip(activation, 0, 1)
        
        # Find hotspot
        flat_idx = np.argmax(activation)
        hotspot_y, hotspot_x = flat_idx // self.W, flat_idx % self.W
        
        return {
            'activation_map': activation,
            'mean': float(np.mean(activation)),
            'max': float(np.max(activation)),
            'active_fraction': float(np.mean(activation > 0.2)),
            'hotspot': (hotspot_y, hotspot_x),
            'n_active': int(np.sum(activation > 0.2)),
            'structure': self.config.name,
        }


class NociceptorGrid3D:
    """
    3D spatial nociceptor grid for volumetric structures (e.g., fat pad).
    
    NumPy implementation.
    """
    
    def __init__(self, config: StructureConfig):
        self.config = config
        self.D, self.H, self.W = config.grid_shape
        self.n_nociceptors = self.D * self.H * self.W
        
        # Initialize thresholds (3D)
        self.thresholds = self._init_thresholds_3d()
        
        # Initialize sensitivities
        self.sensitivities = self._init_sensitivities_3d()
        
    def _init_thresholds_3d(self) -> np.ndarray:
        """Initialize 3D thresholds (core more sensitive)."""
        # Create coordinate grids for each axis
        d_coords = np.linspace(-1, 1, self.D)
        h_coords = np.linspace(-1, 1, self.H)
        w_coords = np.linspace(-1, 1, self.W)
        
        # Create 3D meshgrid with (D, H, W) shape
        dd, hh, ww = np.meshgrid(d_coords, h_coords, w_coords, indexing='ij')
        
        # Distance from center
        dist = np.sqrt(dd**2 + hh**2 + ww**2) / np.sqrt(3)
        
        t_min, t_max = self.config.threshold_range
        thresholds = t_min + dist * (t_max - t_min)
        
        return thresholds  # Already (D, H, W)
    
    def _init_sensitivities_3d(self) -> np.ndarray:
        """Initialize 3D sensitivities."""
        s_min, s_max = self.config.sensitivity_range
        
        if self.config.innervation_density == 'dense':
            return np.ones((self.D, self.H, self.W)) * s_max
        else:
            return np.ones((self.D, self.H, self.W)) * (s_min + s_max) / 2
    
    def process(self, stress_volume: np.ndarray) -> Dict:
        """
        Process a 3D stress volume.
        
        Args:
            stress_volume: (D, H, W) or (channels, D, H, W) stress values
        """
        # Handle multi-channel
        if stress_volume.ndim == 4:
            stimulus = np.mean(stress_volume, axis=0)
        else:
            stimulus = stress_volume
        
        # Resize if needed
        if stimulus.shape != (self.D, self.H, self.W):
            from scipy.ndimage import zoom
            zoom_factors = (
                self.D / stimulus.shape[0],
                self.H / stimulus.shape[1],
                self.W / stimulus.shape[2]
            )
            stimulus = zoom(stimulus, zoom_factors, order=1)
        
        # Normalize
        if stimulus.max() > stimulus.min():
            stimulus = (stimulus - stimulus.min()) / (stimulus.max() - stimulus.min())
        
        # Apply thresholds
        excess = stimulus - self.thresholds
        activation = relu(excess) * self.sensitivities
        # Soft saturation: 1 - exp(-x) goes from 0 to 1
        activation = 1.0 - np.exp(-activation)
        activation = np.clip(activation, 0, 1)
        
        # Find hotspot
        flat_idx = np.argmax(activation)
        hotspot_z = flat_idx // (self.H * self.W)
        hotspot_y = (flat_idx % (self.H * self.W)) // self.W
        hotspot_x = flat_idx % self.W
        
        return {
            'activation_volume': activation,
            'mean': float(np.mean(activation)),
            'max': float(np.max(activation)),
            'active_fraction': float(np.mean(activation > 0.2)),
            'hotspot': (hotspot_z, hotspot_y, hotspot_x),
            'n_active': int(np.sum(activation > 0.2)),
            'structure': self.config.name,
        }


# ============================================================================
# Complete Knee Nociceptor System
# ============================================================================

class KneeNociceptorSystem:
    """
    Complete spatial nociceptor system for all innervated knee structures.
    
    NumPy implementation - no PyTorch required.
    """
    
    def __init__(self, configs: Optional[Dict[str, StructureConfig]] = None):
        self.configs = configs or KNEE_STRUCTURE_CONFIGS
        
        # Create appropriate grid for each structure
        self.grids: Dict[str, Union[NociceptorGrid2D, NociceptorGrid3D]] = {}
        
        for name, config in self.configs.items():
            if len(config.grid_shape) == 2:
                self.grids[name] = NociceptorGrid2D(config)
            elif len(config.grid_shape) == 3:
                self.grids[name] = NociceptorGrid3D(config)
        
        # Total nociceptor count
        self.total_nociceptors = sum(
            grid.n_nociceptors for grid in self.grids.values()
        )
    
    def process(self, stress_fields: Dict[str, np.ndarray]) -> Dict:
        """
        Process stress fields for all structures.
        
        Args:
            stress_fields: Dict mapping structure names to stress arrays
            
        Returns:
            Dict with per-structure results and aggregate CNT
        """
        results = {}
        weighted_sum = 0.0
        total_weight = 0.0
        
        for name, grid in self.grids.items():
            if name in stress_fields:
                response = grid.process(stress_fields[name])
                results[name] = response
                
                # Weighted contribution to CNT
                weight = self.configs[name].weight_in_cnt
                weighted_sum += response['mean'] * weight
                total_weight += weight
        
        # Compute aggregate CNT
        if total_weight > 0:
            cnt = weighted_sum / total_weight
        else:
            cnt = 0.0
        
        # Find dominant source
        dominant = None
        max_activation = 0.0
        for name, response in results.items():
            weighted_activation = response['mean'] * self.configs[name].weight_in_cnt
            if weighted_activation > max_activation:
                max_activation = weighted_activation
                dominant = name
        
        return {
            'structures': results,
            'cnt': float(cnt),
            'dominant_source': dominant,
            'active_structures': [
                name for name, r in results.items() if r['mean'] > 0.2
            ],
        }
    
    def get_structure_info(self) -> List[Dict]:
        """Get information about all structures."""
        info = []
        for name, config in self.configs.items():
            grid = self.grids.get(name)
            info.append({
                'key': name,
                'name': config.name,
                'description': config.description,
                'grid_shape': config.grid_shape,
                'n_nociceptors': grid.n_nociceptors if grid else 0,
                'weight': config.weight_in_cnt,
                'density': config.innervation_density,
                'opensim_proxy': config.opensim_proxy,
            })
        return info


# ============================================================================
# Synthetic Stress Field Generator (for testing)
# ============================================================================

class SyntheticStressGenerator:
    """Generate synthetic stress fields for testing."""
    
    def __init__(self, configs: Dict[str, StructureConfig] = None):
        self.configs = configs or KNEE_STRUCTURE_CONFIGS
    
    def generate_normal(self) -> Dict[str, np.ndarray]:
        """Generate stress fields for normal/healthy state."""
        fields = {}
        
        for name, config in self.configs.items():
            shape = config.grid_shape
            # Low uniform stress with slight noise
            base = 0.15 + np.random.rand(*shape) * 0.05
            fields[name] = base
            
        return fields
    
    def generate_overload(self, location: str = 'capsule') -> Dict[str, np.ndarray]:
        """Generate stress fields with overload at specified location."""
        fields = self.generate_normal()
        
        if location in fields:
            shape = self.configs[location].grid_shape
            # Add high stress region
            fields[location] = fields[location] + 0.6
            
            # Add focal hotspot
            center = tuple(s // 2 for s in shape)
            if len(shape) == 2:
                y, x = np.ogrid[:shape[0], :shape[1]]
                dist = np.sqrt((y - center[0])**2 + (x - center[1])**2)
                hotspot = 0.4 * np.exp(-dist**2 / 20)
                fields[location] = fields[location] + hotspot
            elif len(shape) == 3:
                z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
                dist = np.sqrt((z - center[0])**2 + (y - center[1])**2 + (x - center[2])**2)
                hotspot = 0.4 * np.exp(-dist**2 / 20)
                fields[location] = fields[location] + hotspot
        
        return fields
    
    def generate_acl_injury(self) -> Dict[str, np.ndarray]:
        """Generate stress fields simulating ACL injury."""
        fields = self.generate_normal()
        
        # High strain along ACL length (simulating near-rupture)
        acl_shape = self.configs['acl'].grid_shape
        strain_gradient = np.linspace(0.5, 1.0, acl_shape[0])[:, np.newaxis]
        strain_gradient = np.broadcast_to(strain_gradient, acl_shape).copy()
        strain_gradient += np.random.rand(*acl_shape) * 0.1
        fields['acl'] = strain_gradient
        
        # Secondary effects: joint becomes unstable, capsule stressed
        capsule_shape = self.configs['capsule'].grid_shape
        # Anterior-medial capsule more stressed
        y, x = np.ogrid[:capsule_shape[0], :capsule_shape[1]]
        capsule_stress = 0.35 * np.exp(-((y - capsule_shape[0]//3)**2 + x**2) / 60)
        fields['capsule'] = fields['capsule'] + capsule_stress
        
        # MCL also stressed due to pivot shift
        mcl_shape = self.configs['mcl'].grid_shape
        fields['mcl'] = fields['mcl'] + 0.3
        
        return fields
    
    def generate_meniscus_overload(self) -> Dict[str, np.ndarray]:
        """Generate stress fields simulating meniscus/cartilage overload."""
        fields = self.generate_normal()
        
        # High pressure on medial subchondral bone
        medial_shape = self.configs['subchondral_medial'].grid_shape
        y, x = np.ogrid[:medial_shape[0], :medial_shape[1]]
        # Posterior-medial loading pattern (typical OA pattern)
        loading = 0.6 + 0.35 * np.exp(-((y - 10)**2 + (x - 5)**2) / 30)
        fields['subchondral_medial'] = loading
        
        # Also affects fat pad (impingement in knee OA)
        fat_pad_shape = self.configs['fat_pad'].grid_shape
        # Add compression in posterior region
        d, h, w = fat_pad_shape
        d_coords, h_coords, w_coords = np.ogrid[:d, :h, :w]
        fat_pad_stress = 0.4 * np.exp(-((d_coords - d//2)**2 + (h_coords - h//3)**2 + w_coords**2) / 30)
        fields['fat_pad'] = fields['fat_pad'] + fat_pad_stress
        
        # Capsule also stretched due to effusion
        fields['capsule'] = fields['capsule'] + 0.2
        
        return fields


# ============================================================================
# Output Data Classes
# ============================================================================

@dataclass
class NociceptorResult:
    """Result from nociceptor system processing."""
    
    cnt: float
    dominant_source: Optional[str]
    structure_activations: Dict[str, float]
    active_structures: List[str]
    hotspots: Dict[str, Tuple]
    timestamp: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            'cnt': self.cnt,
            'dominant_source': self.dominant_source,
            'structure_activations': self.structure_activations,
            'active_structures': self.active_structures,
            'hotspots': {k: list(v) for k, v in self.hotspots.items()},
            'timestamp': self.timestamp,
        }


def process_to_result(raw_result: Dict, timestamp: float = 0.0) -> NociceptorResult:
    """Convert raw processing result to NociceptorResult."""
    
    activations = {}
    hotspots = {}
    
    for name, data in raw_result.get('structures', {}).items():
        activations[name] = data['mean']
        hotspots[name] = data['hotspot']
    
    return NociceptorResult(
        cnt=raw_result['cnt'],
        dominant_source=raw_result.get('dominant_source'),
        structure_activations=activations,
        active_structures=raw_result.get('active_structures', []),
        hotspots=hotspots,
        timestamp=timestamp,
    )

