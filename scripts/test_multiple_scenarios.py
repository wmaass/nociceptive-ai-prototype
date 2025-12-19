#!/usr/bin/env python
"""
Test Multiple Scenarios

Tests the nociceptor system across different injury scenarios:
- Normal gait
- ACL deficiency
- Meniscus overload
- Patellofemoral pain
- Osteoarthritis progression

Usage:
    conda activate opensim-env
    PYTHONPATH=. python scripts/test_multiple_scenarios.py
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


def test_scenario(scenario_name: str, config, provider, mapper, nociceptor_system):
    """Test a single scenario."""
    print(f"\n{'='*70}")
    print(f"Scenario: {scenario_name.upper()}")
    print(f"{'='*70}")
    
    opensim_frames = provider._generate_synthetic(
        config,
        steps=101,
        duration_s=1.0,
        seed=42,
    )
    
    results = []
    for frame in opensim_frames:
        stress_fields = mapper.map_to_stress_fields(frame)
        raw_result = nociceptor_system.process(stress_fields)
        result = process_to_result(raw_result, timestamp=frame.time)
        
        results.append({
            'time': frame.time,
            'cnt': result.cnt,
            'dominant': result.dominant_source,
            'activations': result.structure_activations,
        })
    
    cnts = np.array([r['cnt'] for r in results])
    times = np.array([r['time'] for r in results])
    
    # Statistics
    print(f"\nCNT Statistics:")
    print(f"  Mean: {cnts.mean():.3f}")
    print(f"  Max:  {cnts.max():.3f}")
    print(f"  Min:  {cnts.min():.3f}")
    print(f"  Std:  {cnts.std():.3f}")
    
    # Dominant sources
    dominant_counts = {}
    for r in results:
        src = r['dominant'] or 'none'
        dominant_counts[src] = dominant_counts.get(src, 0) + 1
    
    print(f"\nDominant Pain Sources:")
    for src, count in sorted(dominant_counts.items(), key=lambda x: -x[1])[:5]:
        pct = count / len(results) * 100
        print(f"  {src:25s} {count:4d} ({pct:.1f}%)")
    
    # Structure activations
    structure_means = {}
    for r in results:
        for struct, act in r['activations'].items():
            if struct not in structure_means:
                structure_means[struct] = []
            structure_means[struct].append(act)
    
    print(f"\nStructure Activation Means:")
    for struct, acts in sorted(structure_means.items(), key=lambda x: -np.mean(x[1]))[:5]:
        mean_act = np.mean(acts)
        print(f"  {struct:25s} {mean_act:.3f}")
    
    return {
        'name': scenario_name,
        'cnt_mean': cnts.mean(),
        'cnt_max': cnts.max(),
        'cnt_min': cnts.min(),
        'cnt_std': cnts.std(),
        'dominant_sources': dominant_counts,
        'structure_activations': {k: np.mean(v) for k, v in structure_means.items()},
    }


def compare_scenarios(scenario_results: list):
    """Compare results across scenarios."""
    print(f"\n{'='*70}")
    print("Scenario Comparison")
    print(f"{'='*70}")
    
    print(f"\n{'Scenario':<25} {'Mean CNT':<12} {'Max CNT':<12} {'Dominant Source':<20}")
    print("-" * 70)
    
    for result in scenario_results:
        dominant = max(result['dominant_sources'].items(), key=lambda x: x[1])[0] if result['dominant_sources'] else 'none'
        print(f"{result['name']:<25} {result['cnt_mean']:<12.3f} {result['cnt_max']:<12.3f} {dominant:<20}")
    
    # Check expected patterns
    print(f"\n{'='*70}")
    print("Expected Pattern Validation")
    print(f"{'='*70}")
    
    results_dict = {r['name']: r for r in scenario_results}
    
    # Normal should have lowest CNT
    if 'normal' in results_dict:
        normal_cnt = results_dict['normal']['cnt_mean']
        print(f"\nNormal Gait:")
        print(f"  CNT: {normal_cnt:.3f}")
        if normal_cnt < 0.25:
            print(f"  ✓ Low CNT (expected for normal gait)")
        else:
            print(f"  ⚠ CNT higher than expected")
    
    # ACL should have elevated CNT, capsule/ACL dominant
    if 'acl_deficient' in results_dict:
        acl_result = results_dict['acl_deficient']
        print(f"\nACL Deficiency:")
        print(f"  CNT: {acl_result['cnt_mean']:.3f}")
        if acl_result['cnt_mean'] > normal_cnt * 1.5:
            print(f"  ✓ Elevated CNT (expected for ACL injury)")
        else:
            print(f"  ⚠ CNT not elevated enough")
        
        dominant = max(acl_result['dominant_sources'].items(), key=lambda x: x[1])[0] if acl_result['dominant_sources'] else 'none'
        if 'capsule' in dominant or 'acl' in dominant:
            print(f"  ✓ Capsule/ACL dominant (expected)")
        else:
            print(f"  ⚠ Dominant source not as expected: {dominant}")
    
    # Meniscus should have fat_pad dominant
    if 'meniscus_overload' in results_dict:
        men_result = results_dict['meniscus_overload']
        print(f"\nMeniscus Overload:")
        print(f"  CNT: {men_result['cnt_mean']:.3f}")
        dominant = max(men_result['dominant_sources'].items(), key=lambda x: x[1])[0] if men_result['dominant_sources'] else 'none'
        if 'fat_pad' in dominant:
            print(f"  ✓ Fat pad dominant (expected)")
        else:
            print(f"  ⚠ Dominant source: {dominant} (expected fat_pad)")


def main():
    print("="*70)
    print("Multiple Scenario Test")
    print("="*70)
    
    # Initialize components
    provider = OpenSimNociceptorProvider(data_dir='data')
    mapper = OpenSimToNociceptorMapper()
    nociceptor_system = KneeNociceptorSystem()
    
    # Test scenarios
    scenarios_to_test = [
        'normal',
        'acl_deficient',
        'meniscus_overload',
    ]
    
    # Add more if available
    for name in ['patellofemoral_pain', 'osteoarthritis']:
        if name in SCENARIOS:
            scenarios_to_test.append(name)
    
    scenario_results = []
    
    for scenario_name in scenarios_to_test:
        if scenario_name not in SCENARIOS:
            print(f"\n⚠ Scenario '{scenario_name}' not found, skipping")
            continue
        
        config = SCENARIOS[scenario_name]
        result = test_scenario(scenario_name, config, provider, mapper, nociceptor_system)
        scenario_results.append(result)
    
    # Compare
    if len(scenario_results) > 1:
        compare_scenarios(scenario_results)
    
    print(f"\n{'='*70}")
    print("Test Complete!")
    print(f"{'='*70}")
    print(f"Tested {len(scenario_results)} scenarios")
    print(f"✓ All scenarios processed successfully")


if __name__ == "__main__":
    main()

