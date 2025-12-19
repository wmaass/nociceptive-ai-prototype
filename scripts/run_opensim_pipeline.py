#!/usr/bin/env python
"""
Complete OpenSim → Nociceptor Pipeline

This script demonstrates the full pipeline from OpenSim model and motion data
to spatial nociceptor activations and CNT computation.

Usage:
    conda activate opensim-env
    cd /path/to/nociceptive-ai-prototype
    PYTHONPATH=. python scripts/run_opensim_pipeline.py

Requirements:
    - OpenSim Python API
    - scipy, numpy
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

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

from dkt.providers import OpenSimNociceptorProvider
from dkt.providers.opensim_nociceptor import (
    OpenSimFrame, 
    OpenSimDataExtractor,
    OpenSimToNociceptorMapper,
)
from dkt.providers.opensim_analysis import OpenSimAnalyzer
from dkt.config import SCENARIOS


@dataclass
class PipelineConfig:
    """Configuration for the complete pipeline."""
    model_path: str
    motion_path: Optional[str] = None
    output_dir: str = "./output"
    scenario: str = "normal"
    n_steps: int = 60
    duration_s: float = 1.0


def load_motion_file(motion_path: str) -> List[Dict[str, float]]:
    """
    Load motion data from OpenSim .mot or .sto file.
    
    Returns list of dicts with time and joint angles.
    """
    frames = []
    
    with open(motion_path, 'r') as f:
        lines = f.readlines()
    
    # Find endheader
    data_start = 0
    for i, line in enumerate(lines):
        if 'endheader' in line.lower():
            data_start = i + 1
            break
    
    # Get column headers
    headers = lines[data_start].strip().split('\t')
    
    # Parse data
    for line in lines[data_start + 1:]:
        if not line.strip():
            continue
        values = line.strip().split('\t')
        if len(values) < len(headers):
            continue
        
        frame = {}
        for header, value in zip(headers, values):
            try:
                frame[header.strip()] = float(value)
            except ValueError:
                continue
        frames.append(frame)
    
    return frames


def motion_to_opensim_frames(motion_data: List[Dict]) -> List[OpenSimFrame]:
    """
    Convert motion file data to OpenSimFrame objects.
    
    Maps joint angles to estimated forces and strains.
    """
    frames = []
    
    for data in motion_data:
        time = data.get('time', 0)
        
        # Get knee angle (look for various naming conventions)
        knee_angle = (
            data.get('knee_angle_r', 0) or 
            data.get('knee_flexion_r', 0) or 
            data.get('knee_r', 0)
        )
        
        # Improved kinematic force estimation with gait cycle variation
        # This is a better approximation until inverse dynamics is working
        gait_phase = (time % 1.0) * 2 * np.pi
        
        # Gait cycle: 0-60% stance, 60-100% swing
        stance_phase = (time % 1.0) < 0.6
        
        if stance_phase:
            # Stance phase: high forces, varies with loading
            phase_in_stance = (time % 1.0) / 0.6  # 0 to 1 within stance
            # Double support (0-10%), single support (10-50%), push-off (50-60%)
            if phase_in_stance < 0.1:
                # Initial contact - high impact
                loading_factor = 0.8 + 0.2 * (phase_in_stance / 0.1)
            elif phase_in_stance < 0.5:
                # Mid-stance - peak loading
                loading_factor = 1.0
            else:
                # Push-off - decreasing load
                loading_factor = 1.0 - 0.3 * ((phase_in_stance - 0.5) / 0.1)
        else:
            # Swing phase: minimal forces
            loading_factor = 0.1
        
        # Base force ~2-3x body weight during stance
        body_weight = 700  # N (70 kg person)
        force_z = -body_weight * (1.0 + 2.0 * loading_factor)
        force_x = body_weight * (0.15 * loading_factor) * np.sin(gait_phase)
        force_y = body_weight * (0.08 * loading_factor) * np.cos(gait_phase * 0.5)
        
        # Improved ligament strain estimation with angle and force dependency
        # ACL: most strained near extension, also increases with anterior force
        if knee_angle < 20:
            acl_strain = 0.04 + (20 - knee_angle) * 0.002 + abs(force_x) / 5000
        elif knee_angle < 40:
            acl_strain = 0.03 - (knee_angle - 20) * 0.0005 + abs(force_x) / 5000
        else:
            acl_strain = 0.02 * np.exp(-(knee_angle - 40) / 50) + abs(force_x) / 8000
        acl_strain = max(0, min(0.15, acl_strain))  # Cap at failure threshold
        
        # PCL: most strained at high flexion
        if knee_angle > 80:
            pcl_strain = 0.025 + (knee_angle - 80) * 0.0008
        elif knee_angle > 50:
            pcl_strain = 0.02 + (knee_angle - 50) * 0.0002
        else:
            pcl_strain = 0.015
        pcl_strain = max(0, min(0.15, pcl_strain))
        
        # MCL: stressed by valgus moments (medial force)
        mcl_base = 0.02 + 0.01 * np.sin(np.radians(knee_angle))
        mcl_force_contribution = abs(force_y) / 4000 if force_y < 0 else 0  # Medial force
        mcl_strain = max(0, min(0.15, mcl_base + mcl_force_contribution))
        
        # LCL: stressed by varus moments (lateral force)
        lcl_base = 0.015 + 0.008 * np.sin(np.radians(knee_angle))
        lcl_force_contribution = abs(force_y) / 5000 if force_y > 0 else 0  # Lateral force
        lcl_strain = max(0, min(0.15, lcl_base + lcl_force_contribution))
        
        frame = OpenSimFrame(
            time=time,
            knee_flexion=knee_angle,
            knee_force_x=force_x,
            knee_force_y=force_y,
            knee_force_z=force_z,
            acl_strain=max(0, acl_strain),
            pcl_strain=max(0, pcl_strain),
            mcl_strain=max(0, mcl_strain),
            lcl_strain=max(0, lcl_strain),
            medial_contact_force=abs(force_z) * 0.55,
            lateral_contact_force=abs(force_z) * 0.45,
            patellofemoral_force=abs(force_z) * 0.3 * (knee_angle / 60),
        )
        frames.append(frame)
    
    return frames


def run_pipeline(config: PipelineConfig):
    """
    Run the complete OpenSim → Nociceptor pipeline.
    """
    print("\n" + "=" * 70)
    print("OpenSim → Nociceptor Pipeline")
    print("=" * 70)
    
    # Initialize components
    mapper = OpenSimToNociceptorMapper()
    
    # Load spatial nociceptors
    from nociceptive_prototype.nfm.spatial_nociceptors import (
        KneeNociceptorSystem,
        process_to_result,
    )
    nociceptor_system = KneeNociceptorSystem()
    
    print(f"\n✓ Nociceptor system initialized")
    print(f"  Total nociceptors: {nociceptor_system.total_nociceptors:,}")
    
    # Step 1: Load or generate motion data
    print(f"\nStep 1: Loading motion data...")
    
    if config.motion_path and Path(config.motion_path).exists() and OPENSIM_AVAILABLE:
        # Use OpenSim analysis for accurate force estimation
        try:
            analyzer = OpenSimAnalyzer(config.model_path)
            print(f"  Using OpenSim inverse dynamics and joint reaction analysis")
            print(f"  Model: {Path(config.model_path).name}")
            print(f"  Motion: {Path(config.motion_path).name}")
            
            output_dir = project_root / "data" / "opensim_output"
            
            # Run joint reaction analysis
            try:
                jr_file = analyzer.run_joint_reaction(
                    str(project_root / config.motion_path),
                    output_dir=str(output_dir),
                )
                print(f"  ✓ Joint reaction analysis completed")
                
                # Validate joint forces against literature
                validation = analyzer.validate_joint_forces(
                    str(jr_file),
                    body_weight_n=700.0,  # ~70kg person
                    verbose=True,
                )
                
            except Exception as e:
                print(f"  ⚠ Joint reaction analysis error: {e}")
                jr_file = None
            
            # Generate frames with analysis
            opensim_frames = analyzer.motion_to_opensim_frames_with_analysis(
                str(project_root / config.motion_path),
                output_dir=str(output_dir),
            )
            print(f"  ✓ Generated {len(opensim_frames)} frames with accurate forces")
        except Exception as e:
            print(f"  ⚠ OpenSim analysis failed: {e}")
            print(f"  Falling back to kinematic estimates...")
            motion_data = load_motion_file(config.motion_path)
            opensim_frames = motion_to_opensim_frames(motion_data)
    elif config.motion_path and Path(config.motion_path).exists():
        # Fallback: kinematic estimates
        motion_data = load_motion_file(config.motion_path)
        print(f"  Loaded {len(motion_data)} frames from {config.motion_path}")
        print(f"  Using kinematic estimates (OpenSim not available)")
        opensim_frames = motion_to_opensim_frames(motion_data)
    else:
        print(f"  Motion file not found, using scenario: {config.scenario}")
        provider = OpenSimNociceptorProvider(data_dir='data')
        scenario_config = SCENARIOS.get(config.scenario, SCENARIOS['normal'])
        opensim_frames = provider._generate_synthetic(
            scenario_config, 
            config.n_steps, 
            config.duration_s, 
            seed=42
        )
        print(f"  Generated {len(opensim_frames)} synthetic frames")
    
    # Step 2: Map to stress fields and process through nociceptors
    print(f"\nStep 2: Processing through spatial nociceptors...")
    
    results = []
    for i, frame in enumerate(opensim_frames):
        # Map OpenSim outputs to stress fields
        stress_fields = mapper.map_to_stress_fields(frame)
        
        # Process through nociceptor system
        raw_result = nociceptor_system.process(stress_fields)
        nociceptor_result = process_to_result(raw_result, timestamp=frame.time)
        
        results.append({
            'time': frame.time,
            'knee_flexion': frame.knee_flexion,
            'acl_strain': frame.acl_strain,
            'cnt': nociceptor_result.cnt,
            'dominant': nociceptor_result.dominant_source,
            'activations': nociceptor_result.structure_activations,
        })
    
    # Step 3: Analyze results
    print(f"\nStep 3: Results Analysis")
    print("-" * 50)
    
    cnts = [r['cnt'] for r in results]
    print(f"  CNT Statistics:")
    print(f"    Mean: {np.mean(cnts):.3f}")
    print(f"    Max:  {np.max(cnts):.3f}")
    print(f"    Min:  {np.min(cnts):.3f}")
    print(f"    Std:  {np.std(cnts):.3f}")
    
    # Dominant sources
    dominant_counts = {}
    for r in results:
        src = r['dominant'] or 'none'
        dominant_counts[src] = dominant_counts.get(src, 0) + 1
    
    print(f"\n  Dominant Pain Sources:")
    for src, count in sorted(dominant_counts.items(), key=lambda x: -x[1])[:5]:
        pct = count / len(results) * 100
        print(f"    {src:25s} {count:4d} ({pct:.1f}%)")
    
    # Sample time points
    print(f"\n  Sample Timepoints:")
    for idx in [0, len(results)//2, len(results)-1]:
        r = results[idx]
        print(f"\n    t={r['time']:.2f}s (knee={r['knee_flexion']:.1f}°)")
        print(f"      CNT: {r['cnt']:.3f} | Dominant: {r['dominant']}")
        top3 = sorted(r['activations'].items(), key=lambda x: -x[1])[:3]
        for name, act in top3:
            bar = '█' * int(act * 20)
            print(f"        {name:20s} {act:.3f} {bar}")
    
    # Step 4: Output visualization
    print(f"\n" + "=" * 70)
    print("CNT Time Series (ASCII)")
    print("-" * 70)
    
    # ASCII plot
    height = 10
    width = 60
    
    cnt_min, cnt_max = min(cnts), max(cnts)
    if cnt_max == cnt_min:
        cnt_max = cnt_min + 0.1
    
    plot = [[' ' for _ in range(width)] for _ in range(height)]
    
    for i, cnt in enumerate(cnts):
        x = int(i * (width - 1) / (len(cnts) - 1)) if len(cnts) > 1 else 0
        y = int((cnt - cnt_min) / (cnt_max - cnt_min) * (height - 1))
        y = height - 1 - y
        if 0 <= x < width and 0 <= y < height:
            plot[y][x] = '●'
    
    print("┌" + "─" * width + "┐")
    for row in plot:
        print("│" + ''.join(row) + "│")
    print("└" + "─" * width + "┘")
    print(f"  y: [{cnt_min:.2f}, {cnt_max:.2f}]  Duration: {results[-1]['time']:.1f}s")
    
    print("\n" + "=" * 70)
    print("Pipeline Complete!")
    print("=" * 70)
    
    return results


def main():
    # Default configuration
    config = PipelineConfig(
        model_path="data/opensim-models/Models/Gait2392_Simbody/gait2392_millard2012muscle.osim",
        motion_path="data/opensim_models/sample_walk.mot",
        scenario="acl_deficient",
        n_steps=60,
        duration_s=1.0,
    )
    
    # Check if model exists
    model_path = project_root / config.model_path
    if model_path.exists():
        print(f"✓ Model found: {model_path.name}")
    else:
        print(f"✗ Model not found at {model_path}")
    
    # Check if motion file exists
    motion_path = project_root / config.motion_path
    if motion_path.exists():
        print(f"✓ Motion file found: {motion_path.name}")
    else:
        print(f"✗ Motion file not found, will use synthetic data")
        config.motion_path = None
    
    # Run pipeline
    results = run_pipeline(config)
    
    print(f"\nGenerated {len(results)} nociceptor results")


if __name__ == "__main__":
    main()

