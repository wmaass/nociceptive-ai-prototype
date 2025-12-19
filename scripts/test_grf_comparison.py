#!/usr/bin/env python
"""
Test InverseDynamicsTool with and without GRF

Compares joint moments computed with and without ground reaction forces
to validate that GRF improves accuracy.

Usage:
    conda activate opensim-env
    PYTHONPATH=. python scripts/test_grf_comparison.py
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


def test_without_grf(model_path: str, motion_path: str, output_dir: str):
    """Run inverse dynamics without GRF."""
    print("\n" + "="*70)
    print("Test 1: InverseDynamicsTool WITHOUT GRF")
    print("="*70)
    
    analyzer = OpenSimAnalyzer(model_path)
    
    id_output = analyzer.run_inverse_dynamics(
        motion_path,
        grf_file=None,
        output_dir=str(Path(output_dir) / "without_grf"),
    )
    
    if not id_output.exists():
        print(f"✗ Output not found: {id_output}")
        return None
    
    moments = analyzer.extract_moments_from_inverse_dynamics(str(id_output))
    print(f"✓ Completed - extracted {len(moments)-1} moment signals")
    
    return moments


def test_with_grf(model_path: str, motion_path: str, grf_xml: str, output_dir: str):
    """Run inverse dynamics with GRF."""
    print("\n" + "="*70)
    print("Test 2: InverseDynamicsTool WITH GRF")
    print("="*70)
    
    analyzer = OpenSimAnalyzer(model_path)
    
    id_output = analyzer.run_inverse_dynamics(
        motion_path,
        grf_file=grf_xml,
        output_dir=str(Path(output_dir) / "with_grf"),
    )
    
    if not id_output.exists():
        print(f"✗ Output not found: {id_output}")
        return None
    
    moments = analyzer.extract_moments_from_inverse_dynamics(str(id_output))
    print(f"✓ Completed - extracted {len(moments)-1} moment signals")
    
    return moments


def compare_results(moments_without: dict, moments_with: dict):
    """Compare moments with and without GRF."""
    print("\n" + "="*70)
    print("Comparison: With vs Without GRF")
    print("="*70)
    
    if not moments_without or not moments_with:
        print("✗ Cannot compare - missing data")
        return
    
    # Find knee moments
    knee_moment_key = None
    for key in moments_without.keys():
        if 'knee' in key.lower() and 'moment' in key.lower() and 'r' in key.lower():
            knee_moment_key = key
            break
    
    if not knee_moment_key:
        print("✗ Could not find knee moment")
        return
    
    moments_no_grf = moments_without[knee_moment_key]
    moments_grf = moments_with[knee_moment_key]
    times = moments_without['time']
    
    print(f"\nKnee Moment Comparison ({knee_moment_key}):")
    print(f"\nWithout GRF:")
    print(f"  Range: {moments_no_grf.min():.1f} to {moments_no_grf.max():.1f} Nm")
    print(f"  Peak: {abs(moments_no_grf).max():.1f} Nm")
    print(f"  Mean: {moments_no_grf.mean():.1f} Nm")
    print(f"  Std: {moments_no_grf.std():.1f} Nm")
    
    print(f"\nWith GRF:")
    print(f"  Range: {moments_grf.min():.1f} to {moments_grf.max():.1f} Nm")
    print(f"  Peak: {abs(moments_grf).max():.1f} Nm")
    print(f"  Mean: {moments_grf.mean():.1f} Nm")
    print(f"  Std: {moments_grf.std():.1f} Nm")
    
    # Differences
    diff = moments_grf - moments_no_grf
    abs_diff = np.abs(diff)
    
    print(f"\nDifferences (With GRF - Without GRF):")
    print(f"  Mean absolute difference: {abs_diff.mean():.1f} Nm")
    print(f"  Max absolute difference: {abs_diff.max():.1f} Nm")
    print(f"  Relative difference: {abs_diff.mean() / abs(moments_no_grf).max() * 100:.1f}%")
    
    # Check if GRF makes a significant difference
    if abs_diff.mean() > 10.0:  # More than 10 Nm difference
        print(f"\n✓ GRF makes significant difference ({abs_diff.mean():.1f} Nm mean)")
        print(f"  Using GRF improves moment accuracy")
    elif abs_diff.mean() > 1.0:
        print(f"\n⚠ GRF makes small difference ({abs_diff.mean():.1f} Nm mean)")
        print(f"  GRF may be helpful but not critical")
    else:
        print(f"\n⚠ GRF makes minimal difference ({abs_diff.mean():.1f} Nm mean)")
        print(f"  GRF may not be necessary for this motion")
    
    # Temporal patterns
    print(f"\nTemporal Pattern Analysis:")
    # Find peak moments
    peak_idx_no_grf = np.argmax(np.abs(moments_no_grf))
    peak_idx_grf = np.argmax(np.abs(moments_grf))
    
    print(f"  Peak moment time (no GRF): {times[peak_idx_no_grf]:.3f} s")
    print(f"  Peak moment time (with GRF): {times[peak_idx_grf]:.3f} s")
    
    if abs(peak_idx_no_grf - peak_idx_grf) < 5:  # Within 5 frames
        print(f"  ✓ Peak moments occur at similar times")
    else:
        print(f"  ⚠ Peak moments occur at different times")
    
    return {
        'without_grf': moments_no_grf,
        'with_grf': moments_grf,
        'times': times,
        'differences': diff,
    }


def main():
    print("="*70)
    print("GRF Comparison Test")
    print("="*70)
    
    model_path = project_root / "data/opensim-models/Models/Gait2392_Simbody/gait2392_millard2012muscle.osim"
    motion_path = project_root / "data/opensim_models/sample_walk.mot"
    grf_xml = project_root / "data/opensim_models/sample_grf.xml"
    output_dir = project_root / "data/opensim_output"
    
    # Check if GRF XML exists, create if needed
    if not grf_xml.exists():
        print(f"⚠ GRF XML not found: {grf_xml}")
        print("  Creating from .mot file...")
        grf_mot = project_root / "data/opensim_models/sample_grf.mot"
        if grf_mot.exists():
            from scripts.create_external_loads_xml import load_grf_mot, create_external_loads_xml
            grf_data = load_grf_mot(str(grf_mot))
            create_external_loads_xml(grf_data, str(grf_xml), data_file=str(grf_mot))
        else:
            print("  Generating sample GRF...")
            from scripts.generate_sample_grf import generate_grf_data
            generate_grf_data(output_path=str(grf_mot))
            from scripts.create_external_loads_xml import load_grf_mot, create_external_loads_xml
            grf_data = load_grf_mot(str(grf_mot))
            create_external_loads_xml(grf_data, str(grf_xml), data_file=str(grf_mot))
    
    if not model_path.exists():
        print(f"✗ Model not found: {model_path}")
        return
    
    if not motion_path.exists():
        print(f"✗ Motion file not found: {motion_path}")
        return
    
    # Test without GRF
    moments_without = test_without_grf(
        str(model_path),
        str(motion_path),
        str(output_dir),
    )
    
    # Test with GRF
    moments_with = test_with_grf(
        str(model_path),
        str(motion_path),
        str(grf_xml),
        str(output_dir),
    )
    
    # Compare
    if moments_without and moments_with:
        results = compare_results(moments_without, moments_with)
        
        print("\n" + "="*70)
        print("Summary")
        print("="*70)
        print("✓ GRF comparison test complete!")
        print("\nRecommendations:")
        if results and results['differences'].mean() > 10.0:
            print("  - Use GRF for more accurate moment computation")
            print("  - GRF significantly improves results")
        else:
            print("  - GRF may be optional for this motion")
            print("  - Consider using GRF for more complex activities")
    
    print("\n✓ Test complete!")


if __name__ == "__main__":
    main()

