"""
Phase Transition Visualization and Analysis

Provides visualization and analysis tools for phase transitions.
"""

from __future__ import annotations

from typing import List, Dict
import numpy as np

from nociceptive_prototype.nfm.phase_model import (
    PhaseState,
    PhaseTransition,
    PainPhase,
    get_phase_name,
)


def visualize_phases_ascii(
    phase_states: List[PhaseState],
    width: int = 70,
    height: int = 20,
) -> str:
    """
    Create ASCII visualization of phase transitions.
    
    Args:
        phase_states: List of phase states
        width: Width of plot
        height: Height of plot
        
    Returns:
        ASCII string representation
    """
    if len(phase_states) == 0:
        return "No phase data"
    
    times = np.array([s.time for s in phase_states])
    cnts = np.array([s.cnt for s in phase_states])
    phases = np.array([s.phase for s in phase_states])
    
    # Normalize times to 0-1
    time_range = times.max() - times.min()
    if time_range > 0:
        normalized_times = (times - times.min()) / time_range
    else:
        normalized_times = np.zeros_like(times)
    
    # Create grid
    grid = [[' ' for _ in range(width)] for _ in range(height)]
    
    # Phase colors (ASCII)
    phase_chars = {
        PainPhase.SAFE: '.',
        PainPhase.ALARM: '!',
        PainPhase.ADAPTATION: '=',
        PainPhase.SENSITIZED: '#',
        PainPhase.IMPAIRMENT: '@',
    }
    
    # Map CNT to y position
    cnt_min, cnt_max = cnts.min(), cnts.max()
    cnt_range = cnt_max - cnt_min if cnt_max > cnt_min else 1.0
    
    for i, (t, cnt, phase) in enumerate(zip(normalized_times, cnts, phases)):
        x = int(t * (width - 1))
        y = int((cnt - cnt_min) / cnt_range * (height - 1))
        y = height - 1 - y  # Flip y-axis
        
        if 0 <= x < width and 0 <= y < height:
            grid[y][x] = phase_chars.get(phase, '?')
    
    # Build output
    lines = []
    lines.append("=" * width)
    lines.append("Phase Visualization")
    lines.append("=" * width)
    lines.append("")
    lines.append("Legend:")
    lines.append("  . = Safe (Phase 0)")
    lines.append("  ! = Alarm (Phase 1)")
    lines.append("  = = Adaptation (Phase 2)")
    lines.append("  # = Sensitized (Phase 3)")
    lines.append("  @ = Impairment (Phase 4)")
    lines.append("")
    lines.append("CNT Range: {:.3f} - {:.3f}".format(cnt_min, cnt_max))
    lines.append("")
    
    for row in grid:
        lines.append(''.join(row))
    
    lines.append("")
    lines.append("=" * width)
    
    return '\n'.join(lines)


def analyze_transitions(
    transitions: List[PhaseTransition],
) -> Dict[str, any]:
    """
    Analyze phase transitions.
    
    Args:
        transitions: List of phase transitions
        
    Returns:
        Dictionary with analysis results
    """
    if len(transitions) == 0:
        return {
            'n_transitions': 0,
            'transition_matrix': {},
            'common_transitions': [],
        }
    
    # Count transitions
    transition_counts = {}
    for trans in transitions:
        key = (trans.from_phase, trans.to_phase)
        transition_counts[key] = transition_counts.get(key, 0) + 1
    
    # Find most common transitions
    common = sorted(
        transition_counts.items(),
        key=lambda x: -x[1]
    )[:5]
    
    return {
        'n_transitions': len(transitions),
        'transition_matrix': {
            f"{get_phase_name(f)} -> {get_phase_name(t)}": count
            for (f, t), count in transition_counts.items()
        },
        'common_transitions': [
            {
                'from': get_phase_name(f),
                'to': get_phase_name(t),
                'count': count,
            }
            for (f, t), count in common
        ],
    }


def print_phase_summary(
    phase_states: List[PhaseState],
    transitions: List[PhaseTransition],
):
    """Print summary of phases and transitions."""
    if len(phase_states) == 0:
        print("No phase data")
        return
    
    # Phase distribution
    phase_counts = {}
    for state in phase_states:
        phase_name = get_phase_name(state.phase)
        phase_counts[phase_name] = phase_counts.get(phase_name, 0) + 1
    
    total = len(phase_states)
    
    print("\n" + "=" * 70)
    print("Phase Distribution")
    print("=" * 70)
    for phase_name, count in sorted(phase_counts.items(), key=lambda x: -x[1]):
        pct = count / total * 100
        print(f"  {phase_name:15s} {count:4d} ({pct:5.1f}%)")
    
    # Transitions
    if transitions:
        print("\n" + "=" * 70)
        print("Phase Transitions")
        print("=" * 70)
        print(f"  Total transitions: {len(transitions)}")
        
        analysis = analyze_transitions(transitions)
        print(f"\n  Common transitions:")
        for trans_info in analysis['common_transitions'][:5]:
            print(f"    {trans_info['from']:15s} -> {trans_info['to']:15s} ({trans_info['count']}x)")
    
    print("=" * 70)

