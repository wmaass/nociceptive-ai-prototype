#!/usr/bin/env python
"""
Test InverseDynamicsTool as Alternative to AnalyzeTool

This script tests whether InverseDynamicsTool can compute joint moments
without requiring a states file, which would bypass the AnalyzeTool issue.

Usage:
    conda activate opensim-env
    PYTHONPATH=. python scripts/test_inverse_dynamics.py
"""

import sys
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import opensim as osim
    OPENSIM_AVAILABLE = True
    print(f"✓ OpenSim {osim.__version__} loaded")
except ImportError:
    OPENSIM_AVAILABLE = False
    osim = None
    print("✗ OpenSim not available")
    sys.exit(1)

import numpy as np
from dkt.providers.opensim_analysis import OpenSimAnalyzer


def test_inverse_dynamics_without_grf():
    """Test InverseDynamicsTool without GRF (just coordinates)."""
    print("\n" + "="*70)
    print("Test 1: InverseDynamicsTool WITHOUT GRF")
    print("="*70)
    
    model_path = project_root / "data/opensim-models/Models/Gait2392_Simbody/gait2392_millard2012muscle.osim"
    motion_path = project_root / "data/opensim_models/sample_walk.mot"
    output_dir = project_root / "data/opensim_output"
    
    if not model_path.exists():
        print(f"✗ Model not found: {model_path}")
        return False
    
    if not motion_path.exists():
        print(f"✗ Motion file not found: {motion_path}")
        return False
    
    print(f"Model: {model_path.name}")
    print(f"Motion: {motion_path.name}")
    print(f"Output: {output_dir}")
    
    try:
        analyzer = OpenSimAnalyzer(str(model_path))
        
        # Run inverse dynamics without GRF
        print("\nRunning inverse dynamics (no GRF)...")
        id_output = analyzer.run_inverse_dynamics(
            str(motion_path),
            grf_file=None,
            output_dir=str(output_dir),
        )
        
        if id_output.exists():
            print(f"✓ Inverse dynamics completed!")
            print(f"  Output: {id_output.name}")
            
            # Load and inspect results
            storage = osim.Storage(str(id_output))
            n_frames = storage.getSize()
            print(f"  Frames: {n_frames}")
            
            if n_frames > 0:
                # Get column labels
                labels = storage.getColumnLabels()
                print(f"  Columns: {labels.getSize()}")
                print(f"  Sample columns:")
                for i in range(min(5, labels.getSize())):
                    print(f"    - {labels.get(i)}")
                
                # Extract sample data
                sv = storage.getStateVector(0)
                data = sv.getData()
                print(f"  First frame data size: {data.getSize()}")
                
                # Check for joint moments (typically in Nm)
                # Look for knee moments
                for i in range(labels.getSize()):
                    label = labels.get(i).lower()
                    if 'knee' in label and ('moment' in label or 'torque' in label):
                        print(f"  Found knee moment: {labels.get(i)}")
                        # Extract values
                        moments = []
                        for j in range(n_frames):
                            sv = storage.getStateVector(j)
                            moments.append(sv.getData().get(i))
                        moments = np.array(moments)
                        print(f"    Range: {moments.min():.1f} to {moments.max():.1f} Nm")
                        print(f"    Mean: {moments.mean():.1f} Nm")
                        print(f"    Peak: {abs(moments).max():.1f} Nm")
            
            return True
        else:
            print(f"✗ Output file not found: {id_output}")
            return False
            
    except Exception as e:
        print(f"✗ Inverse dynamics failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_inverse_dynamics_with_grf():
    """Test InverseDynamicsTool with GRF file."""
    print("\n" + "="*70)
    print("Test 2: InverseDynamicsTool WITH GRF")
    print("="*70)
    
    model_path = project_root / "data/opensim-models/Models/Gait2392_Simbody/gait2392_millard2012muscle.osim"
    motion_path = project_root / "data/opensim_models/sample_walk.mot"
    grf_path = project_root / "data/opensim_models/sample_grf.mot"
    output_dir = project_root / "data/opensim_output"
    
    if not grf_path.exists():
        print(f"⚠ GRF file not found: {grf_path}")
        print("  Generating GRF file...")
        from scripts.generate_sample_grf import generate_grf_data
        generate_grf_data(
            duration=1.0,
            dt=0.01,
            body_weight=700.0,
            output_path=str(grf_path),
        )
    
    print(f"Model: {model_path.name}")
    print(f"Motion: {motion_path.name}")
    print(f"GRF: {grf_path.name}")
    print(f"Output: {output_dir}")
    
    try:
        analyzer = OpenSimAnalyzer(str(model_path))
        
        # Run inverse dynamics with GRF
        print("\nRunning inverse dynamics (with GRF)...")
        id_output = analyzer.run_inverse_dynamics(
            str(motion_path),
            grf_file=str(grf_path),
            output_dir=str(output_dir),
        )
        
        if id_output.exists():
            print(f"✓ Inverse dynamics with GRF completed!")
            print(f"  Output: {id_output.name}")
            
            # Load and inspect results
            storage = osim.Storage(str(id_output))
            n_frames = storage.getSize()
            print(f"  Frames: {n_frames}")
            
            if n_frames > 0:
                # Get column labels
                labels = storage.getColumnLabels()
                print(f"  Columns: {labels.getSize()}")
                
                # Extract knee moments
                for i in range(labels.getSize()):
                    label = labels.get(i).lower()
                    if 'knee' in label and ('moment' in label or 'torque' in label):
                        moments = []
                        for j in range(n_frames):
                            sv = storage.getStateVector(j)
                            moments.append(sv.getData().get(i))
                        moments = np.array(moments)
                        print(f"  {labels.get(i)}:")
                        print(f"    Range: {moments.min():.1f} to {moments.max():.1f} Nm")
                        print(f"    Peak: {abs(moments).max():.1f} Nm")
            
            return True
        else:
            print(f"✗ Output file not found: {id_output}")
            return False
            
    except Exception as e:
        print(f"✗ Inverse dynamics with GRF failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def compare_results():
    """Compare results with and without GRF."""
    print("\n" + "="*70)
    print("Comparison: With vs Without GRF")
    print("="*70)
    
    output_dir = project_root / "data/opensim_output"
    id_without = output_dir / "inverse_dynamics.sto"
    
    if id_without.exists():
        storage = osim.Storage(str(id_without))
        print(f"✓ Results available for comparison")
        print(f"  File: {id_without.name}")
        print(f"  Frames: {storage.getSize()}")
    else:
        print("⚠ No results to compare")


def main():
    print("="*70)
    print("InverseDynamicsTool Test")
    print("="*70)
    
    # Test 1: Without GRF
    success1 = test_inverse_dynamics_without_grf()
    
    # Test 2: With GRF
    success2 = test_inverse_dynamics_with_grf()
    
    # Compare
    compare_results()
    
    # Summary
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print(f"InverseDynamicsTool without GRF: {'✓ SUCCESS' if success1 else '✗ FAILED'}")
    print(f"InverseDynamicsTool with GRF: {'✓ SUCCESS' if success2 else '✗ FAILED'}")
    
    if success1 or success2:
        print("\n✓ InverseDynamicsTool works! This can be used as an alternative to AnalyzeTool.")
        print("  Next steps:")
        print("  1. Extract joint moments from results")
        print("  2. Compute joint forces from moments (if needed)")
        print("  3. Use forces for nociceptor system")
    else:
        print("\n✗ InverseDynamicsTool failed. May need ExternalLoads XML format for GRF.")


if __name__ == "__main__":
    main()
