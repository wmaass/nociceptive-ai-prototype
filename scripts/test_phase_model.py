#!/usr/bin/env python
"""
Test Phase Model

Tests the computational phase model for detecting pain-like phases from CNT dynamics.

Usage:
    PYTHONPATH=. python scripts/test_phase_model.py
"""

import sys
from pathlib import Path
import numpy as np

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from nociceptive_prototype.nfm.phase_model import (
    PhaseDetector,
    PainPhase,
    get_phase_name,
    get_phase_description,
)
from nociceptive_prototype.nfm.phase_transitions import (
    visualize_phases_ascii,
    analyze_transitions,
    print_phase_summary,
)


def generate_test_cnt_sequence(scenario: str = "normal") -> tuple:
    """Generate test CNT sequence for different scenarios."""
    times = np.linspace(0, 2.0, 200)  # 2 seconds, 200 frames
    
    if scenario == "normal":
        # Low, stable CNT
        cnts = 0.15 + 0.05 * np.sin(2 * np.pi * times)
    
    elif scenario == "alarm":
        # Spike at t=0.5s
        cnts = 0.15 + 0.05 * np.sin(2 * np.pi * times)
        spike_idx = int(0.5 / 2.0 * len(times))
        cnts[spike_idx:spike_idx+10] += 0.3
    
    elif scenario == "adaptation":
        # Elevated but stable
        cnts = 0.4 + 0.05 * np.sin(2 * np.pi * times)
    
    elif scenario == "sensitized":
        # High CNT, slow decay
        cnts = 0.6 * np.exp(-times / 5.0) + 0.3
    
    elif scenario == "impairment":
        # Very high CNT
        cnts = 0.75 + 0.1 * np.sin(2 * np.pi * times)
    
    else:
        # Mixed scenario
        cnts = 0.2 + 0.1 * np.sin(2 * np.pi * times)
        # Add spike
        spike_idx = int(0.3 / 2.0 * len(times))
        cnts[spike_idx:spike_idx+5] += 0.4
        # Add gradual increase
        cnts[int(1.0 / 2.0 * len(times)):] += 0.2
    
    return times, np.clip(cnts, 0.0, 1.0)


def test_phase_detection():
    """Test phase detection on various scenarios."""
    print("="*70)
    print("Phase Model Test")
    print("="*70)
    
    detector = PhaseDetector()
    
    scenarios = ["normal", "alarm", "adaptation", "sensitized", "impairment", "mixed"]
    
    for scenario in scenarios:
        print(f"\n{'='*70}")
        print(f"Scenario: {scenario.upper()}")
        print(f"{'='*70}")
        
        times, cnts = generate_test_cnt_sequence(scenario)
        
        # Detect phases
        phase_states = detector.detect_phases(cnts, times)
        
        # Detect transitions
        transitions = detector.detect_transitions(phase_states)
        
        # Print summary
        print_phase_summary(phase_states, transitions)
        
        # Visualize
        print("\n" + visualize_phases_ascii(phase_states))
        
        # Show sample phase states
        print(f"\nSample Phase States:")
        for i in [0, len(phase_states)//4, len(phase_states)//2, 3*len(phase_states)//4, len(phase_states)-1]:
            if i < len(phase_states):
                state = phase_states[i]
                print(f"  t={state.time:.2f}s: {get_phase_name(state.phase)} "
                      f"(CNT={state.cnt:.3f}, confidence={state.confidence:.2f})")


def main():
    test_phase_detection()
    print("\n✓ Phase model test complete!")


if __name__ == "__main__":
    main()

