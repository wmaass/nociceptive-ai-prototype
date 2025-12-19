#!/usr/bin/env python
"""
Validate Force Estimates from InverseDynamicsTool

Compares estimated forces from moments against biomechanics literature:
- Normal gait: 2-4x body weight (BW) peak force
- Stance phase: 2-3x BW
- Running: 4-8x BW

Usage:
    conda activate opensim-env
    PYTHONPATH=. python scripts/validate_force_estimates.py
"""

import sys
from pathlib import Path
import numpy as np

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import opensim as osim
    OPENSIM_AVAILABLE = True
except ImportError:
    OPENSIM_AVAILABLE = False
    print("✗ OpenSim not available")
    sys.exit(1)

from dkt.providers.opensim_analysis import OpenSimAnalyzer


def validate_force_estimates(
    model_path: str,
    motion_path: str,
    body_weight_n: float = 700.0,  # ~70kg person
):
    """
    Validate force estimates from InverseDynamicsTool moments.
    
    Args:
        model_path: Path to OpenSim model
        motion_path: Path to motion file
        body_weight_n: Body weight in Newtons
    """
    print("="*70)
    print("Force Estimate Validation")
    print("="*70)
    print(f"Body Weight: {body_weight_n:.1f} N (~{body_weight_n/9.81:.1f} kg)")
    print()
    
    # Initialize analyzer
    analyzer = OpenSimAnalyzer(model_path)
    
    # Run inverse dynamics
    output_dir = project_root / "data" / "opensim_output"
    print("Running inverse dynamics...")
    id_output = analyzer.run_inverse_dynamics(
        motion_path,
        grf_file=None,
        output_dir=str(output_dir),
    )
    
    if not id_output.exists():
        print(f"✗ Inverse dynamics output not found: {id_output}")
        return
    
    # Extract moments
    print("Extracting moments...")
    moments_data = analyzer.extract_moments_from_inverse_dynamics(str(id_output))
    
    # Find knee moment
    knee_moment_key = None
    for key in moments_data.keys():
        if 'knee' in key.lower() and 'moment' in key.lower() and 'r' in key.lower():
            knee_moment_key = key
            break
    
    if not knee_moment_key:
        print("✗ Could not find knee moment in output")
        return
    
    knee_moments = moments_data[knee_moment_key]
    times = moments_data['time']
    
    print(f"✓ Extracted {len(knee_moments)} moment values")
    print(f"  Moment range: {knee_moments.min():.1f} to {knee_moments.max():.1f} Nm")
    print(f"  Peak moment: {abs(knee_moments).max():.1f} Nm")
    print()
    
    # Estimate forces from moments
    print("Estimating forces from moments...")
    moment_arm = 0.05  # meters (5cm typical for knee)
    
    # Method 1: Simple division
    forces_simple = np.abs(knee_moments) / moment_arm
    forces_simple = np.clip(forces_simple, 0.0, 3000.0)
    
    # Method 2: More sophisticated (considering joint angle)
    # Load motion to get knee angles
    motion = osim.Storage(motion_path)
    knee_angles = []
    labels = motion.getColumnLabels()
    knee_angle_idx = None
    for i in range(labels.getSize()):
        if 'knee' in labels.get(i).lower() and 'angle' in labels.get(i).lower():
            knee_angle_idx = i
            break
    
    if knee_angle_idx is not None:
        for i in range(motion.getSize()):
            sv = motion.getStateVector(i)
            angle_rad = sv.getData().get(knee_angle_idx)
            knee_angles.append(np.degrees(angle_rad))
    else:
        # Estimate from time
        knee_angles = [20 + 40 * np.sin(2 * np.pi * t) for t in times]
    
    knee_angles = np.array(knee_angles)
    
    # Moment arm varies with knee angle (simplified model)
    # Typical: 0.03-0.07m depending on flexion
    moment_arms = 0.03 + 0.04 * (1 - np.abs(np.sin(np.radians(knee_angles))))
    forces_improved = np.abs(knee_moments) / np.maximum(moment_arms, 0.01)
    forces_improved = np.clip(forces_improved, 0.0, 3000.0)
    
    # Convert to body weight multiples
    forces_simple_bw = forces_simple / body_weight_n
    forces_improved_bw = forces_improved / body_weight_n
    
    # Statistics
    print("Force Estimates:")
    print(f"  Simple method (constant moment arm):")
    print(f"    Mean: {forces_simple.mean():.1f} N ({forces_simple_bw.mean():.2f}x BW)")
    print(f"    Peak: {forces_simple.max():.1f} N ({forces_simple_bw.max():.2f}x BW)")
    print(f"    Range: {forces_simple.min():.1f} to {forces_simple.max():.1f} N")
    print()
    print(f"  Improved method (angle-dependent moment arm):")
    print(f"    Mean: {forces_improved.mean():.1f} N ({forces_improved_bw.mean():.2f}x BW)")
    print(f"    Peak: {forces_improved.max():.1f} N ({forces_improved_bw.max():.2f}x BW)")
    print(f"    Range: {forces_improved.min():.1f} to {forces_improved.max():.1f} N")
    print()
    
    # Validation against literature
    print("="*70)
    print("Validation Against Literature")
    print("="*70)
    
    # Literature values
    literature_ranges = {
        'normal_gait': (2.0, 4.0),  # 2-4x BW
        'stance_phase': (2.0, 3.0),  # 2-3x BW
        'running': (4.0, 8.0),  # 4-8x BW
        'stair_climbing': (3.0, 5.0),  # 3-5x BW
    }
    
    print("Expected ranges (from biomechanics literature):")
    for activity, (min_bw, max_bw) in literature_ranges.items():
        print(f"  {activity.replace('_', ' ').title()}: {min_bw}-{max_bw}x BW")
    print()
    
    # Check simple method
    peak_simple_bw = forces_simple_bw.max()
    mean_simple_bw = forces_simple_bw.mean()
    
    print("Simple Method Validation:")
    if 2.0 <= peak_simple_bw <= 4.0:
        print(f"  ✓ Peak force ({peak_simple_bw:.2f}x BW) in normal gait range (2-4x BW)")
    elif peak_simple_bw < 2.0:
        print(f"  ⚠ Peak force ({peak_simple_bw:.2f}x BW) lower than expected (may be partial cycle)")
    else:
        print(f"  ⚠ Peak force ({peak_simple_bw:.2f}x BW) higher than normal gait (may be running/stair climbing)")
    
    if 0.5 <= mean_simple_bw <= 3.0:
        print(f"  ✓ Mean force ({mean_simple_bw:.2f}x BW) in reasonable range")
    else:
        print(f"  ⚠ Mean force ({mean_simple_bw:.2f}x BW) outside expected range")
    print()
    
    # Check improved method
    peak_improved_bw = forces_improved_bw.max()
    mean_improved_bw = forces_improved_bw.mean()
    
    print("Improved Method Validation:")
    if 2.0 <= peak_improved_bw <= 4.0:
        print(f"  ✓ Peak force ({peak_improved_bw:.2f}x BW) in normal gait range (2-4x BW)")
    elif peak_improved_bw < 2.0:
        print(f"  ⚠ Peak force ({peak_improved_bw:.2f}x BW) lower than expected (may be partial cycle)")
    else:
        print(f"  ⚠ Peak force ({peak_improved_bw:.2f}x BW) higher than normal gait (may be running/stair climbing)")
    
    if 0.5 <= mean_improved_bw <= 3.0:
        print(f"  ✓ Mean force ({mean_improved_bw:.2f}x BW) in reasonable range")
    else:
        print(f"  ⚠ Mean force ({mean_improved_bw:.2f}x BW) outside expected range")
    print()
    
    # Temporal pattern check
    print("Temporal Pattern Check:")
    # Check if forces vary with gait cycle
    if len(forces_improved) > 10:
        # Check for stance phase (should have higher forces)
        stance_indices = np.where((times % 1.0) < 0.6)[0]
        swing_indices = np.where((times % 1.0) >= 0.6)[0]
        
        if len(stance_indices) > 0 and len(swing_indices) > 0:
            stance_forces = forces_improved[stance_indices]
            swing_forces = forces_improved[swing_indices]
            
            stance_mean_bw = stance_forces.mean() / body_weight_n
            swing_mean_bw = swing_forces.mean() / body_weight_n
            
            print(f"  Stance phase mean: {stance_mean_bw:.2f}x BW")
            print(f"  Swing phase mean: {swing_mean_bw:.2f}x BW")
            
            if stance_mean_bw > swing_mean_bw * 1.5:
                print(f"  ✓ Stance phase forces higher than swing (realistic pattern)")
            else:
                print(f"  ⚠ Stance/swing force difference smaller than expected")
    print()
    
    # Summary
    print("="*70)
    print("Summary")
    print("="*70)
    
    best_peak = max(peak_simple_bw, peak_improved_bw)
    best_mean = max(mean_simple_bw, mean_improved_bw)
    
    if 2.0 <= best_peak <= 4.0 and 0.5 <= best_mean <= 3.0:
        print("✓ Force estimates are within expected ranges for normal gait")
        print("  The moment-to-force conversion appears reasonable.")
    else:
        print("⚠ Force estimates are outside expected ranges")
        print("  May need to adjust moment arm or conversion method.")
    
    print()
    print("Recommendations:")
    if peak_improved_bw > peak_simple_bw * 1.1:
        print("  - Use improved method (angle-dependent moment arm)")
    else:
        print("  - Simple method is sufficient")
    
    if best_peak < 2.0:
        print("  - Consider: Motion file may represent partial gait cycle")
        print("  - Consider: Moment arm may be too large")
    elif best_peak > 4.0:
        print("  - Consider: Motion may represent running/stair climbing")
        print("  - Consider: Moment arm may be too small")
    
    return {
        'simple': {
            'peak_bw': peak_simple_bw,
            'mean_bw': mean_simple_bw,
            'forces': forces_simple,
        },
        'improved': {
            'peak_bw': peak_improved_bw,
            'mean_bw': mean_improved_bw,
            'forces': forces_improved,
        },
        'moments': knee_moments,
        'times': times,
    }


def main():
    model_path = project_root / "data/opensim-models/Models/Gait2392_Simbody/gait2392_millard2012muscle.osim"
    motion_path = project_root / "data/opensim_models/sample_walk.mot"
    
    if not model_path.exists():
        print(f"✗ Model not found: {model_path}")
        return
    
    if not motion_path.exists():
        print(f"✗ Motion file not found: {motion_path}")
        return
    
    results = validate_force_estimates(
        str(model_path),
        str(motion_path),
        body_weight_n=700.0,
    )
    
    if results:
        print("\n✓ Validation complete!")


if __name__ == "__main__":
    main()

