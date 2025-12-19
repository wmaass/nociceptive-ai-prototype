"""
OpenSim Forward Dynamics

Generates states (velocities, accelerations) from coordinates using forward dynamics.
This is needed for AnalyzeTool which requires states, not just coordinates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np

try:
    import opensim as osim
    OPENSIM_AVAILABLE = True
except ImportError:
    OPENSIM_AVAILABLE = False
    osim = None


class ForwardDynamicsGenerator:
    """
    Generate states from coordinates using forward dynamics.
    
    This allows us to use AnalyzeTool which requires states files.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize with OpenSim model.
        
        Args:
            model_path: Path to .osim model file
        """
        if not OPENSIM_AVAILABLE:
            raise ImportError("OpenSim not available")
        
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = osim.Model(str(self.model_path))
        self.model.initSystem()
    
    def generate_states_from_coordinates(
        self,
        coordinates_file: str,
        output_file: Optional[str] = None,
        use_spline: bool = True,
    ) -> str:
        """
        Generate states file from coordinates using spline interpolation.
        
        This creates velocities and accelerations from coordinate positions
        by differentiating the coordinate trajectories.
        
        Args:
            coordinates_file: Path to coordinates file (.mot or .sto)
            output_file: Output states file path (optional)
            use_spline: Use spline interpolation for smooth derivatives
            
        Returns:
            Path to generated states file
        """
        if output_file is None:
            output_file = str(Path(coordinates_file).with_suffix('.states.sto'))
        
        # Load coordinates
        coords_storage = osim.Storage(coordinates_file)
        
        # Create states storage
        states_storage = osim.Storage()
        states_storage.setName("GeneratedStates")
        
        # Get coordinate labels
        coord_labels = coords_storage.getColumnLabels()
        n_coords = coord_labels.getSize()
        
        # Extract coordinate data
        times = []
        coord_data = []
        
        for i in range(coords_storage.getSize()):
            state_vector = coords_storage.getStateVector(i)
            times.append(state_vector.getTime())
            data = state_vector.getData()
            row = [data.get(j) for j in range(data.getSize())]
            coord_data.append(row)
        
        times = np.array(times)
        coord_data = np.array(coord_data)
        
        # Compute velocities and accelerations
        if use_spline:
            # Use spline interpolation for smooth derivatives
            from scipy.interpolate import UnivariateSpline
            
            velocities = np.zeros_like(coord_data)
            accelerations = np.zeros_like(coord_data)
            
            for j in range(n_coords):
                # Fit spline
                spline = UnivariateSpline(times, coord_data[:, j], s=0, k=3)
                
                # Compute derivatives
                velocities[:, j] = spline.derivative(n=1)(times)
                accelerations[:, j] = spline.derivative(n=2)(times)
        else:
            # Simple finite differences
            dt = times[1] - times[0] if len(times) > 1 else 0.01
            
            velocities = np.gradient(coord_data, dt, axis=0)
            accelerations = np.gradient(velocities, dt, axis=0)
        
        # Create states storage with time, coordinates, velocities
        # OpenSim states format: time, coord0, coord1, ..., vel0, vel1, ...
        state_labels = osim.ArrayStr()
        state_labels.append("time")
        
        # Add coordinate labels
        for i in range(n_coords):
            state_labels.append(coord_labels.get(i))
        
        # Add velocity labels
        for i in range(n_coords):
            label = coord_labels.get(i) + "_u"  # _u suffix for velocities
            state_labels.append(label)
        
        states_storage.setColumnLabels(state_labels)
        
        # Add state vectors
        for i in range(len(times)):
            state_vector = osim.StateVector()
            state_vector.setTime(times[i])
            
            # Create data array: coords + velocities
            data = osim.Vector(n_coords * 2)
            for j in range(n_coords):
                data.set(j, coord_data[i, j])  # Coordinate
                data.set(j + n_coords, velocities[i, j])  # Velocity
            
            state_vector.setData(data)
            states_storage.append(state_vector)
        
        # Write to file
        states_storage.printToFile(output_file)
        
        print(f"Generated states file: {output_file}")
        print(f"  Frames: {len(times)}")
        print(f"  Coordinates: {n_coords}")
        
        return output_file
    
    def run_forward_dynamics_simulation(
        self,
        coordinates_file: str,
        grf_file: Optional[str] = None,
        output_file: Optional[str] = None,
    ) -> str:
        """
        Run forward dynamics simulation to generate states.
        
        This is more accurate than spline interpolation but slower.
        Requires muscle activations or external forces.
        
        Args:
            coordinates_file: Input coordinates
            grf_file: Optional ground reaction forces
            output_file: Output states file
            
        Returns:
            Path to generated states file
        """
        if output_file is None:
            output_file = str(Path(coordinates_file).with_suffix('.forward_dynamics.sto'))
        
        # This would require:
        # 1. Setting up forward dynamics tool
        # 2. Providing muscle activations or controls
        # 3. Running simulation
        
        # For now, fall back to spline method
        print("Forward dynamics simulation not yet implemented, using spline method")
        return self.generate_states_from_coordinates(coordinates_file, output_file)


def generate_states_for_analysis(
    model_path: str,
    coordinates_file: str,
    output_file: Optional[str] = None,
) -> str:
    """
    Convenience function to generate states from coordinates.
    
    Args:
        model_path: Path to OpenSim model
        coordinates_file: Path to coordinates file
        output_file: Optional output path
        
    Returns:
        Path to generated states file
    """
    generator = ForwardDynamicsGenerator(model_path)
    return generator.generate_states_from_coordinates(coordinates_file, output_file)

