#!/usr/bin/env python
"""
Generate Sample Ground Reaction Force (GRF) Data

Creates a synthetic GRF file for OpenSim inverse dynamics analysis.
This is useful when you don't have experimental GRF data.

Usage:
    python scripts/generate_sample_grf.py --output data/opensim_models/sample_grf.mot
"""

import argparse
import numpy as np
from pathlib import Path


def generate_grf_data(
    duration: float = 1.0,
    dt: float = 0.01,
    body_weight: float = 700,  # N
    output_path: str = "sample_grf.mot",
):
    """
    Generate synthetic ground reaction force data.
    
    Creates a typical gait pattern with:
    - Double support phases (both feet on ground)
    - Single support phases (one foot on ground)
    - Swing phases (no contact)
    
    Args:
        duration: Duration in seconds
        dt: Time step in seconds
        body_weight: Body weight in Newtons
        output_path: Output file path
    """
    times = np.arange(0, duration + dt, dt)
    n_frames = len(times)
    
    # Initialize arrays
    # Right foot GRF
    r_fx = np.zeros(n_frames)
    r_fy = np.zeros(n_frames)
    r_fz = np.zeros(n_frames)
    r_mx = np.zeros(n_frames)
    r_my = np.zeros(n_frames)
    r_mz = np.zeros(n_frames)
    r_px = np.zeros(n_frames)  # Point of application
    r_py = np.zeros(n_frames)
    r_pz = np.zeros(n_frames)
    
    # Left foot GRF
    l_fx = np.zeros(n_frames)
    l_fy = np.zeros(n_frames)
    l_fz = np.zeros(n_frames)
    l_mx = np.zeros(n_frames)
    l_my = np.zeros(n_frames)
    l_mz = np.zeros(n_frames)
    l_px = np.zeros(n_frames)
    l_py = np.zeros(n_frames)
    l_pz = np.zeros(n_frames)
    
    for i, t in enumerate(times):
        # Normalized time in gait cycle (0-1)
        cycle_time = (t % 1.0) / 1.0
        
        # Right foot: stance from 0-60% of cycle
        if cycle_time < 0.6:
            phase_in_stance = cycle_time / 0.6
            
            # Vertical force (Fz) - typical double hump pattern
            if phase_in_stance < 0.1:
                # Initial contact - impact peak
                r_fz[i] = body_weight * (0.5 + 0.5 * (phase_in_stance / 0.1))
            elif phase_in_stance < 0.5:
                # Mid-stance - weight acceptance
                r_fz[i] = body_weight * (1.0 + 0.3 * np.sin(np.pi * (phase_in_stance - 0.1) / 0.4))
            else:
                # Push-off - propulsive peak
                r_fz[i] = body_weight * (0.7 + 0.4 * ((phase_in_stance - 0.5) / 0.1))
            
            # Anterior-posterior force (Fx) - braking then propulsion
            if phase_in_stance < 0.3:
                # Braking phase
                r_fx[i] = -body_weight * 0.2 * (1 - phase_in_stance / 0.3)
            else:
                # Propulsion phase
                r_fx[i] = body_weight * 0.25 * ((phase_in_stance - 0.3) / 0.3)
            
            # Medial-lateral force (Fy) - small, varies with phase
            r_fy[i] = body_weight * 0.05 * np.sin(2 * np.pi * phase_in_stance)
            
            # Point of application (COP) - moves from heel to toe
            r_px[i] = 0.05 + 0.15 * phase_in_stance  # 5cm to 20cm forward
            r_py[i] = 0.02 * np.sin(np.pi * phase_in_stance)  # Lateral movement
            r_pz[i] = 0.0  # Ground level
            
            # Moments (small, typically < 50 Nm)
            r_mx[i] = body_weight * 0.01 * np.sin(2 * np.pi * phase_in_stance)
            r_my[i] = body_weight * 0.01 * np.cos(2 * np.pi * phase_in_stance)
            r_mz[i] = body_weight * 0.02 * (phase_in_stance - 0.5)
        else:
            # Swing phase - no forces
            r_fx[i] = 0.0
            r_fy[i] = 0.0
            r_fz[i] = 0.0
        
        # Left foot: stance from 60-100% of cycle (opposite phase)
        left_cycle = (cycle_time + 0.5) % 1.0
        if left_cycle < 0.6:
            phase_in_stance = left_cycle / 0.6
            
            # Same pattern as right foot
            if phase_in_stance < 0.1:
                l_fz[i] = body_weight * (0.5 + 0.5 * (phase_in_stance / 0.1))
            elif phase_in_stance < 0.5:
                l_fz[i] = body_weight * (1.0 + 0.3 * np.sin(np.pi * (phase_in_stance - 0.1) / 0.4))
            else:
                l_fz[i] = body_weight * (0.7 + 0.4 * ((phase_in_stance - 0.5) / 0.1))
            
            if phase_in_stance < 0.3:
                l_fx[i] = -body_weight * 0.2 * (1 - phase_in_stance / 0.3)
            else:
                l_fx[i] = body_weight * 0.25 * ((phase_in_stance - 0.3) / 0.3)
            
            l_fy[i] = body_weight * 0.05 * np.sin(2 * np.pi * phase_in_stance)
            l_px[i] = 0.05 + 0.15 * phase_in_stance
            l_py[i] = 0.02 * np.sin(np.pi * phase_in_stance)
            l_pz[i] = 0.0
            l_mx[i] = body_weight * 0.01 * np.sin(2 * np.pi * phase_in_stance)
            l_my[i] = body_weight * 0.01 * np.cos(2 * np.pi * phase_in_stance)
            l_mz[i] = body_weight * 0.02 * (phase_in_stance - 0.5)
    
    # Write to OpenSim .mot format
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("GroundReactionForces\n")
        f.write("version=1\n")
        f.write(f"nRows={n_frames}\n")
        f.write("nColumns=19\n")
        f.write("inDegrees=no\n")
        f.write("endheader\n")
        f.write("time\t")
        f.write("ground_force_r_vx\tground_force_r_vy\tground_force_r_vz\t")
        f.write("ground_force_r_px\tground_force_r_py\tground_force_r_pz\t")
        f.write("ground_torque_r_x\tground_torque_r_y\tground_torque_r_z\t")
        f.write("ground_force_l_vx\tground_force_l_vy\tground_force_l_vz\t")
        f.write("ground_force_l_px\tground_force_l_py\tground_force_l_pz\t")
        f.write("ground_torque_l_x\tground_torque_l_y\tground_torque_l_z\n")
        
        for i in range(n_frames):
            f.write(f"{times[i]:.6f}\t")
            f.write(f"{r_fx[i]:.6f}\t{r_fy[i]:.6f}\t{r_fz[i]:.6f}\t")
            f.write(f"{r_px[i]:.6f}\t{r_py[i]:.6f}\t{r_pz[i]:.6f}\t")
            f.write(f"{r_mx[i]:.6f}\t{r_my[i]:.6f}\t{r_mz[i]:.6f}\t")
            f.write(f"{l_fx[i]:.6f}\t{l_fy[i]:.6f}\t{l_fz[i]:.6f}\t")
            f.write(f"{l_px[i]:.6f}\t{l_py[i]:.6f}\t{l_pz[i]:.6f}\t")
            f.write(f"{l_mx[i]:.6f}\t{l_my[i]:.6f}\t{l_mz[i]:.6f}\n")
    
    print(f"Generated GRF file: {output_path}")
    print(f"  Duration: {duration}s")
    print(f"  Frames: {n_frames}")
    print(f"  Body weight: {body_weight}N ({body_weight/9.81:.1f}kg)")
    print(f"  Peak vertical force: {max(np.max(r_fz), np.max(l_fz)):.1f}N ({max(np.max(r_fz), np.max(l_fz))/body_weight:.2f}x BW)")


def main():
    parser = argparse.ArgumentParser(description="Generate sample GRF data for OpenSim")
    parser.add_argument("--output", "-o", default="data/opensim_models/sample_grf.mot",
                       help="Output file path")
    parser.add_argument("--duration", "-d", type=float, default=1.0,
                       help="Duration in seconds")
    parser.add_argument("--dt", type=float, default=0.01,
                       help="Time step in seconds")
    parser.add_argument("--body-weight", "-w", type=float, default=700,
                       help="Body weight in Newtons")
    
    args = parser.parse_args()
    
    generate_grf_data(
        duration=args.duration,
        dt=args.dt,
        body_weight=args.body_weight,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()

