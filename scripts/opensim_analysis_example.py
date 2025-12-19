#!/usr/bin/env python
"""
OpenSim Analysis Example

Demonstrates how to run OpenSim analyses (JointReaction, MuscleAnalysis)
and extract nociceptor-relevant signals from motion data.

Usage:
    # With conda environment:
    conda activate opensim-env
    PYTHONPATH=. python scripts/opensim_analysis_example.py
    
    # Or with direct path:
    PYTHONPATH=. /path/to/opensim-env/bin/python scripts/opensim_analysis_example.py

Requirements:
    - OpenSim Python API (conda install -c opensim-org opensim)
    - An OpenSim model file (.osim)
    - Motion data (.mot or .sto file)
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

try:
    import opensim as osim
    OPENSIM_AVAILABLE = True
except ImportError:
    OPENSIM_AVAILABLE = False
    print("WARNING: OpenSim not available. Install with: conda install -c opensim-org opensim")


@dataclass
class AnalysisConfig:
    """Configuration for OpenSim analysis."""
    model_path: str
    motion_path: str
    output_dir: str = "./opensim_output"
    start_time: float = 0.0
    end_time: float = -1.0  # -1 = use motion end time


def run_joint_reaction_analysis(config: AnalysisConfig) -> Optional[Path]:
    """
    Run JointReaction analysis to get joint forces/moments.
    
    This provides capsule loading signals for nociceptors.
    
    Returns path to output .sto file.
    """
    if not OPENSIM_AVAILABLE:
        return None
    
    # Load model
    model = osim.Model(config.model_path)
    model.initSystem()
    
    # Create analysis
    jr = osim.JointReaction()
    jr.setName("JointReaction")
    jr.setModel(model)
    
    # Specify joints to analyze
    joint_names = osim.ArrayStr()
    joint_names.append("knee_r")  # Right knee
    jr.setJointNames(joint_names)
    
    # Set body on which to report forces
    on_body = osim.ArrayStr()
    on_body.append("child")  # Report forces on tibia
    jr.setOnBody(on_body)
    
    # Set frame in which to express forces
    in_frame = osim.ArrayStr()
    in_frame.append("child")  # Express in tibia frame
    jr.setInFrame(in_frame)
    
    # Add analysis to model
    model.addAnalysis(jr)
    
    # Create tool for analysis
    analyze = osim.AnalyzeTool(config.model_path)
    analyze.setModel(model)
    analyze.setModelFilename(config.model_path)
    analyze.setCoordinatesFileName(config.motion_path)
    
    # Set time range
    if config.end_time > 0:
        analyze.setStartTime(config.start_time)
        analyze.setFinalTime(config.end_time)
    
    # Set output directory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    analyze.setResultsDir(str(output_dir))
    
    # Run analysis
    print(f"Running JointReaction analysis...")
    analyze.run()
    
    # Return path to output
    return output_dir / "JointReaction_ReactionLoads.sto"


def run_muscle_analysis(config: AnalysisConfig) -> Optional[Path]:
    """
    Run MuscleAnalysis to get muscle forces and fiber lengths.
    
    This provides muscle/tendon loading for nociceptors.
    
    Returns path to output .sto file.
    """
    if not OPENSIM_AVAILABLE:
        return None
    
    # Load model
    model = osim.Model(config.model_path)
    model.initSystem()
    
    # Create muscle analysis
    ma = osim.MuscleAnalysis()
    ma.setName("MuscleAnalysis")
    ma.setModel(model)
    
    # Compute muscle forces
    ma.setComputeMoments(True)
    
    # Add to model
    model.addAnalysis(ma)
    
    # Run using AnalyzeTool
    analyze = osim.AnalyzeTool(config.model_path)
    analyze.setModel(model)
    analyze.setCoordinatesFileName(config.motion_path)
    
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    analyze.setResultsDir(str(output_dir))
    
    print(f"Running MuscleAnalysis...")
    analyze.run()
    
    return output_dir / "MuscleAnalysis_Force.sto"


def compute_ligament_strain_from_kinematics(
    model_path: str,
    motion_path: str,
) -> Dict[str, np.ndarray]:
    """
    Compute ligament strains from joint kinematics.
    
    OpenSim doesn't model ligaments by default, so we compute strain
    from joint angles using geometric relationships.
    
    This provides ligament nociceptor signals.
    """
    if not OPENSIM_AVAILABLE:
        return {}
    
    model = osim.Model(model_path)
    state = model.initSystem()
    
    # Load motion
    motion = osim.Storage(motion_path)
    n_frames = motion.getSize()
    
    # Get time array
    times = np.zeros(n_frames)
    for i in range(n_frames):
        times[i] = motion.getStateVector(i).getTime()
    
    # ACL strain estimation based on knee flexion
    # From biomechanics literature: ACL is taut in extension, slack in flexion
    # Strain increases with tibial anterior translation and internal rotation
    
    acl_strain = np.zeros(n_frames)
    pcl_strain = np.zeros(n_frames)
    mcl_strain = np.zeros(n_frames)
    lcl_strain = np.zeros(n_frames)
    
    # Get coordinate indices
    coord_set = model.getCoordinateSet()
    knee_flex_idx = None
    for i in range(coord_set.getSize()):
        coord = coord_set.get(i)
        if 'knee' in coord.getName().lower() and 'flexion' in coord.getName().lower():
            knee_flex_idx = i
            break
    
    if knee_flex_idx is None:
        print("Warning: Could not find knee flexion coordinate")
        return {'time': times}
    
    for i in range(n_frames):
        state_vector = motion.getStateVector(i)
        
        # Get knee flexion angle (degrees)
        # This is a simplified estimation - real ligament strain requires
        # detailed musculoskeletal model with ligament attachments
        knee_flex = state_vector.getData().get(knee_flex_idx)
        
        # ACL: most strained near full extension (0°), relaxed at 90° flexion
        # Simplified linear model: strain decreases with flexion
        if knee_flex < 30:
            acl_strain[i] = 0.03 + (30 - knee_flex) * 0.002
        else:
            acl_strain[i] = 0.02 * np.exp(-(knee_flex - 30) / 60)
        
        # PCL: most strained at high flexion (>90°)
        if knee_flex > 90:
            pcl_strain[i] = 0.02 + (knee_flex - 90) * 0.001
        else:
            pcl_strain[i] = 0.015
        
        # MCL/LCL: stressed by varus/valgus moments (not captured in sagittal plane motion)
        # Using a simple baseline with flexion-dependent variation
        mcl_strain[i] = 0.02 + 0.01 * np.sin(np.radians(knee_flex))
        lcl_strain[i] = 0.015 + 0.008 * np.sin(np.radians(knee_flex))
    
    return {
        'time': times,
        'acl_strain': acl_strain,
        'pcl_strain': pcl_strain,
        'mcl_strain': mcl_strain,
        'lcl_strain': lcl_strain,
    }


def extract_nociceptor_inputs(
    joint_reaction_file: Path,
    muscle_analysis_file: Path,
    ligament_strains: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Extract nociceptor-relevant signals from OpenSim analysis outputs.
    
    Combines joint forces, muscle forces, and ligament strains into
    a unified format for the nociceptor system.
    """
    if not OPENSIM_AVAILABLE:
        return {}
    
    signals = {}
    
    # Load joint reaction forces
    if joint_reaction_file and joint_reaction_file.exists():
        jr_storage = osim.Storage(str(joint_reaction_file))
        n_frames = jr_storage.getSize()
        
        times = np.zeros(n_frames)
        knee_force_x = np.zeros(n_frames)
        knee_force_y = np.zeros(n_frames)
        knee_force_z = np.zeros(n_frames)
        
        for i in range(n_frames):
            sv = jr_storage.getStateVector(i)
            times[i] = sv.getTime()
            data = sv.getData()
            
            # Column indices depend on model - these are typical
            # Format: joint_force_x, joint_force_y, joint_force_z, moment_x, moment_y, moment_z
            if data.getSize() >= 6:
                knee_force_x[i] = data.get(0)
                knee_force_y[i] = data.get(1)
                knee_force_z[i] = data.get(2)
        
        signals['time'] = times
        signals['knee_force_x'] = knee_force_x
        signals['knee_force_y'] = knee_force_y
        signals['knee_force_z'] = knee_force_z
        signals['knee_force_magnitude'] = np.sqrt(
            knee_force_x**2 + knee_force_y**2 + knee_force_z**2
        )
    
    # Add ligament strains
    signals.update(ligament_strains)
    
    # Load muscle forces (for muscle/tendon nociceptors)
    if muscle_analysis_file and muscle_analysis_file.exists():
        ma_storage = osim.Storage(str(muscle_analysis_file))
        # Extract quadriceps, hamstrings, gastrocnemius forces
        # Column names depend on model
        pass  # Implementation depends on specific model
    
    return signals


def demo_synthetic_analysis():
    """
    Demonstrate analysis with synthetic data (no OpenSim model required).
    """
    print("\n" + "=" * 60)
    print("Demo: Synthetic Nociceptor Analysis")
    print("=" * 60)
    
    from dkt.providers import OpenSimNociceptorProvider
    from dkt.config import SCENARIOS
    
    # Create provider (uses synthetic data when no OpenSim files available)
    provider = OpenSimNociceptorProvider(data_dir='data')
    
    print("\nRunning scenarios:")
    for scenario_name in ['normal', 'acl_deficient', 'meniscus_overload']:
        config = SCENARIOS[scenario_name]
        result = provider.generate(config, steps=60, duration_s=6.0, seed=42)
        
        cnt_mean = result.context.get('cnt_mean', 0)
        cnt_max = result.context.get('cnt_max', 0)
        
        print(f"\n  {scenario_name}:")
        print(f"    CNT: {cnt_mean:.3f} (max: {cnt_max:.3f})")
        
        if 'nociceptor_results' in result.context:
            nr = result.context['nociceptor_results'][30]  # Mid-point
            dominant = nr.get('dominant_source', 'unknown')
            print(f"    Dominant source: {dominant}")


def main():
    print("OpenSim Analysis for Nociceptive AI")
    print("=" * 60)
    
    if OPENSIM_AVAILABLE:
        print(f"OpenSim version: {osim.__version__}")
        print("\nTo run full analysis, you need:")
        print("  1. OpenSim model file (.osim)")
        print("  2. Motion data file (.mot or .sto)")
        print("\nExample usage:")
        print("  config = AnalysisConfig(")
        print("      model_path='gait2392_simbody.osim',")
        print("      motion_path='subject01_walk.mot',")
        print("  )")
        print("  jr_output = run_joint_reaction_analysis(config)")
    else:
        print("OpenSim not installed. Using synthetic data.")
    
    # Run demo with synthetic data
    demo_synthetic_analysis()
    
    print("\n" + "=" * 60)
    print("Next steps:")
    print("  1. Download sample OpenSim models from:")
    print("     https://simtk.org/projects/opensim")
    print("  2. Run inverse kinematics on your motion capture data")
    print("  3. Run JointReaction and MuscleAnalysis")
    print("  4. Feed results to OpenSimNociceptorProvider")


if __name__ == "__main__":
    main()

