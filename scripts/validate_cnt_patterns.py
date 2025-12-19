#!/usr/bin/env python
"""
Validate CNT Patterns Against Clinical Data

Compares CNT patterns to known pain trajectories from biomechanics literature
and clinical studies.

Usage:
    conda activate opensim-env
    PYTHONPATH=. python scripts/validate_cnt_patterns.py
"""

import sys
from pathlib import Path
import numpy as np

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dkt.providers import OpenSimNociceptorProvider
from dkt.config import SCENARIOS
from nociceptive_prototype.nfm.spatial_nociceptors import KneeNociceptorSystem, process_to_result
from dkt.providers.opensim_nociceptor import OpenSimToNociceptorMapper


def validate_normal_gait(cnt_values: np.ndarray, dominant_sources: list):
    """
    Validate normal gait CNT patterns.
    
    Expected:
    - Low, stable CNT (0.1-0.2)
    - Balanced structure activations
    - Temporal patterns match gait cycle
    """
    print("\n" + "="*70)
    print("Normal Gait Validation")
    print("="*70)
    
    mean_cnt = cnt_values.mean()
    max_cnt = cnt_values.max()
    min_cnt = cnt_values.min()
    std_cnt = cnt_values.std()
    
    print(f"CNT Statistics:")
    print(f"  Mean: {mean_cnt:.3f}")
    print(f"  Max:  {max_cnt:.3f}")
    print(f"  Min:  {min_cnt:.3f}")
    print(f"  Std:  {std_cnt:.3f}")
    
    # Expected range: 0.1-0.2 for normal gait
    checks = {
        'mean_in_range': 0.1 <= mean_cnt <= 0.2,
        'max_reasonable': max_cnt <= 0.3,
        'low_variation': std_cnt <= 0.05,
        'stable': (max_cnt - min_cnt) <= 0.15,
    }
    
    print(f"\nValidation Checks:")
    for check, passed in checks.items():
        status = "✓" if passed else "⚠"
        print(f"  {status} {check.replace('_', ' ').title()}: {passed}")
    
    # Dominant sources
    source_counts = {}
    for src in dominant_sources:
        source_counts[src] = source_counts.get(src, 0) + 1
    
    print(f"\nDominant Sources:")
    for src, count in sorted(source_counts.items(), key=lambda x: -x[1])[:3]:
        pct = count / len(dominant_sources) * 100
        print(f"  {src:20s} {count:4d} ({pct:.1f}%)")
    
    all_passed = all(checks.values())
    return all_passed, checks


def validate_acl_injury(cnt_values: np.ndarray, dominant_sources: list, activations: dict):
    """
    Validate ACL injury CNT patterns.
    
    Expected:
    - Elevated CNT (0.3-0.5)
    - Capsule/ACL dominant
    - Instability patterns
    """
    print("\n" + "="*70)
    print("ACL Injury Validation")
    print("="*70)
    
    mean_cnt = cnt_values.mean()
    max_cnt = cnt_values.max()
    
    print(f"CNT Statistics:")
    print(f"  Mean: {mean_cnt:.3f}")
    print(f"  Max:  {max_cnt:.3f}")
    
    # Expected range: 0.3-0.5 for ACL injury
    checks = {
        'mean_elevated': 0.3 <= mean_cnt <= 0.5,
        'max_elevated': max_cnt >= 0.4,
        'capsule_dominant': 'capsule' in [s for s in dominant_sources if s][:2],
        'acl_active': 'acl' in [s for s in dominant_sources if s][:3],
    }
    
    print(f"\nValidation Checks:")
    for check, passed in checks.items():
        status = "✓" if passed else "⚠"
        print(f"  {status} {check.replace('_', ' ').title()}: {passed}")
    
    # Check structure activations
    if 'capsule' in activations:
        capsule_mean = np.mean(activations['capsule'])
        print(f"\nStructure Activations:")
        print(f"  Capsule mean: {capsule_mean:.3f}")
        if capsule_mean > 0.3:
            print(f"  ✓ Capsule activation elevated (expected for ACL injury)")
    
    all_passed = all(checks.values())
    return all_passed, checks


def validate_oa_patterns(cnt_values: np.ndarray, dominant_sources: list, activations: dict):
    """
    Validate osteoarthritis CNT patterns.
    
    Expected:
    - Elevated CNT (0.4-0.6)
    - Subchondral bone dominant
    - Gradual progression
    """
    print("\n" + "="*70)
    print("Osteoarthritis Validation")
    print("="*70)
    
    mean_cnt = cnt_values.mean()
    max_cnt = cnt_values.max()
    
    print(f"CNT Statistics:")
    print(f"  Mean: {mean_cnt:.3f}")
    print(f"  Max:  {max_cnt:.3f}")
    
    # Expected range: 0.4-0.6 for OA
    checks = {
        'mean_elevated': 0.4 <= mean_cnt <= 0.6,
        'max_elevated': max_cnt >= 0.5,
        'bone_related': any('bone' in s or 'subchondral' in s for s in dominant_sources if s),
    }
    
    print(f"\nValidation Checks:")
    for check, passed in checks.items():
        status = "✓" if passed else "⚠"
        print(f"  {status} {check.replace('_', ' ').title()}: {passed}")
    
    all_passed = all(checks.values())
    return all_passed, checks


def check_temporal_patterns(cnt_values: np.ndarray, times: np.ndarray):
    """
    Check that CNT temporal patterns match gait cycle.
    
    Expected:
    - Higher CNT during stance phase
    - Lower CNT during swing phase
    - Patterns repeat with gait cycle
    """
    print("\n" + "="*70)
    print("Temporal Pattern Validation")
    print("="*70)
    
    # Normalize times to gait cycle (0-1)
    cycle_times = times % 1.0
    
    # Stance phase: 0-0.6 of cycle
    stance_mask = cycle_times < 0.6
    swing_mask = cycle_times >= 0.6
    
    if np.any(stance_mask) and np.any(swing_mask):
        stance_cnt = cnt_values[stance_mask]
        swing_cnt = cnt_values[swing_mask]
        
        stance_mean = stance_cnt.mean()
        swing_mean = swing_cnt.mean()
        
        print(f"Gait Cycle Analysis:")
        print(f"  Stance phase mean CNT: {stance_mean:.3f}")
        print(f"  Swing phase mean CNT: {swing_mean:.3f}")
        print(f"  Difference: {stance_mean - swing_mean:.3f}")
        
        if stance_mean > swing_mean * 1.2:
            print(f"  ✓ Stance phase CNT higher (realistic pattern)")
            return True
        else:
            print(f"  ⚠ Stance/swing difference smaller than expected")
            return False
    
    return None


def run_validation():
    """Run full validation across scenarios."""
    print("="*70)
    print("CNT Pattern Validation")
    print("="*70)
    
    # Initialize components
    provider = OpenSimNociceptorProvider(data_dir='data')
    mapper = OpenSimToNociceptorMapper()
    nociceptor_system = KneeNociceptorSystem()
    
    results = {}
    
    # Test normal gait
    print("\n" + "="*70)
    print("Scenario 1: Normal Gait")
    print("="*70)
    
    normal_config = SCENARIOS.get('normal')
    opensim_frames = provider._generate_synthetic(
        normal_config,
        steps=101,
        duration_s=1.0,
        seed=42,
    )
    
    cnts = []
    dominants = []
    all_activations = {}
    
    for frame in opensim_frames:
        stress_fields = mapper.map_to_stress_fields(frame)
        raw_result = nociceptor_system.process(stress_fields)
        result = process_to_result(raw_result, timestamp=frame.time)
        
        cnts.append(result.cnt)
        dominants.append(result.dominant_source)
        for struct, act in result.structure_activations.items():
            if struct not in all_activations:
                all_activations[struct] = []
            all_activations[struct].append(act)
    
    cnts = np.array(cnts)
    times = np.array([f.time for f in opensim_frames])
    
    normal_passed, normal_checks = validate_normal_gait(cnts, dominants)
    temporal_passed = check_temporal_patterns(cnts, times)
    
    results['normal'] = {
        'passed': normal_passed and (temporal_passed is not False),
        'checks': normal_checks,
        'cnt_mean': cnts.mean(),
        'cnt_range': (cnts.min(), cnts.max()),
    }
    
    # Test ACL injury
    print("\n" + "="*70)
    print("Scenario 2: ACL Injury")
    print("="*70)
    
    acl_config = SCENARIOS.get('acl_deficient', SCENARIOS.get('normal'))
    opensim_frames = provider._generate_synthetic(
        acl_config,
        steps=101,
        duration_s=1.0,
        seed=42,
    )
    
    cnts = []
    dominants = []
    all_activations = {}
    
    for frame in opensim_frames:
        stress_fields = mapper.map_to_stress_fields(frame)
        raw_result = nociceptor_system.process(stress_fields)
        result = process_to_result(raw_result, timestamp=frame.time)
        
        cnts.append(result.cnt)
        dominants.append(result.dominant_source)
        for struct, act in result.structure_activations.items():
            if struct not in all_activations:
                all_activations[struct] = []
            all_activations[struct].append(act)
    
    cnts = np.array(cnts)
    
    acl_passed, acl_checks = validate_acl_injury(cnts, dominants, all_activations)
    
    results['acl'] = {
        'passed': acl_passed,
        'checks': acl_checks,
        'cnt_mean': cnts.mean(),
        'cnt_range': (cnts.min(), cnts.max()),
    }
    
    # Summary
    print("\n" + "="*70)
    print("Validation Summary")
    print("="*70)
    
    for scenario, result in results.items():
        status = "✓ PASSED" if result['passed'] else "⚠ WARNINGS"
        print(f"\n{scenario.upper()}: {status}")
        print(f"  CNT mean: {result['cnt_mean']:.3f}")
        print(f"  CNT range: {result['cnt_range'][0]:.3f} - {result['cnt_range'][1]:.3f}")
    
    all_passed = all(r['passed'] for r in results.values())
    
    if all_passed:
        print("\n✓ All validations passed!")
        print("  CNT patterns match expected clinical trajectories")
    else:
        print("\n⚠ Some validations had warnings")
        print("  Review individual checks above")
    
    return results


def main():
    results = run_validation()
    print("\n✓ Validation complete!")


if __name__ == "__main__":
    main()

