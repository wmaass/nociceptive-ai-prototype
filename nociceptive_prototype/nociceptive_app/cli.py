"""
CLI module for the Nociceptive App.

Provides command-line interface for running simulations and visualizations.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from nociceptive_prototype.nfm.spatial_nociceptors import (
    KNEE_STRUCTURE_CONFIGS,
    KneeNociceptorSystem,
    NociceptorResult,
    SyntheticStressGenerator,
    process_to_result,
)


# ============================================================================
# Scenarios
# ============================================================================

SCENARIOS = {
    'normal': {
        'name': 'Normal Gait',
        'description': 'Healthy knee during normal walking',
        'generator': 'generate_normal',
    },
    'capsule_overload': {
        'name': 'Capsule Overload',
        'description': 'Excessive joint loading affecting capsule',
        'generator': 'generate_overload',
        'params': {'location': 'capsule'},
    },
    'fat_pad_overload': {
        'name': 'Fat Pad Impingement',
        'description': 'Hoffa\'s fat pad compression/impingement',
        'generator': 'generate_overload',
        'params': {'location': 'fat_pad'},
    },
    'acl_injury': {
        'name': 'ACL Strain/Injury',
        'description': 'High strain on anterior cruciate ligament',
        'generator': 'generate_acl_injury',
    },
    'meniscus_overload': {
        'name': 'Meniscus/Cartilage Overload',
        'description': 'Excessive medial compartment pressure',
        'generator': 'generate_meniscus_overload',
    },
}


# ============================================================================
# Simulation Runner
# ============================================================================

class NociceptiveSimulation:
    """
    Main simulation class for spatial nociceptor processing.
    """
    
    def __init__(self):
        self.system = KneeNociceptorSystem()
        self.generator = SyntheticStressGenerator()
        self.history: List[NociceptorResult] = []
    
    def run_scenario(
        self,
        scenario: str,
        n_steps: int = 60,
        dt: float = 0.1,
        noise_level: float = 0.05,
    ) -> List[NociceptorResult]:
        """
        Run a simulation scenario.
        
        Args:
            scenario: Name of scenario (from SCENARIOS)
            n_steps: Number of simulation steps
            dt: Time step in seconds
            noise_level: Amount of random noise to add
            
        Returns:
            List of NociceptorResult for each step
        """
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}. Available: {list(SCENARIOS.keys())}")
        
        config = SCENARIOS[scenario]
        gen_method = getattr(self.generator, config['generator'])
        params = config.get('params', {})
        
        results = []
        
        for step in range(n_steps):
            t = step * dt
            
            # Generate base stress fields
            stress_fields = gen_method(**params)
            
            # Add temporal variation
            phase = 2 * np.pi * t / 1.0  # 1 second gait cycle
            gait_factor = 0.8 + 0.2 * np.sin(phase)  # Loading varies with gait
            
            for name in stress_fields:
                stress_fields[name] = stress_fields[name] * gait_factor
                
                # Add noise
                noise = np.random.randn(*stress_fields[name].shape) * noise_level
                stress_fields[name] = stress_fields[name] + noise
            
            # Process through nociceptor system
            raw_result = self.system.process(stress_fields)
            result = process_to_result(raw_result, timestamp=t)
            
            results.append(result)
        
        self.history.extend(results)
        return results
    
    def run_transition(
        self,
        from_scenario: str,
        to_scenario: str,
        n_steps: int = 60,
        transition_steps: int = 20,
        dt: float = 0.1,
    ) -> List[NociceptorResult]:
        """
        Run a transition between two scenarios.
        
        Useful for simulating onset of injury or recovery.
        """
        from_config = SCENARIOS[from_scenario]
        to_config = SCENARIOS[to_scenario]
        
        from_gen = getattr(self.generator, from_config['generator'])
        to_gen = getattr(self.generator, to_config['generator'])
        
        from_params = from_config.get('params', {})
        to_params = to_config.get('params', {})
        
        results = []
        
        for step in range(n_steps):
            t = step * dt
            
            # Compute blend factor
            if step < transition_steps:
                blend = step / transition_steps
            else:
                blend = 1.0
            
            # Generate and blend stress fields
            from_fields = from_gen(**from_params)
            to_fields = to_gen(**to_params)
            
            stress_fields = {}
            for name in from_fields:
                from_val = from_fields[name]
                to_val = to_fields.get(name, from_val)
                stress_fields[name] = (1 - blend) * from_val + blend * to_val
            
            # Add gait variation
            phase = 2 * np.pi * t / 1.0
            gait_factor = 0.8 + 0.2 * np.sin(phase)
            
            for name in stress_fields:
                stress_fields[name] = stress_fields[name] * gait_factor
            
            # Process
            raw_result = self.system.process(stress_fields)
            result = process_to_result(raw_result, timestamp=t)
            
            results.append(result)
        
        self.history.extend(results)
        return results
    
    def clear_history(self):
        """Clear simulation history."""
        self.history = []


# ============================================================================
# Output Formatters
# ============================================================================

def format_result_text(result: NociceptorResult, detailed: bool = False) -> str:
    """Format a single result as text."""
    lines = [
        f"t={result.timestamp:.2f}s | CNT={result.cnt:.3f} | "
        f"Dominant: {result.dominant_source or 'none'}",
    ]
    
    if detailed and result.structure_activations:
        lines.append("  Activations:")
        for name, activation in sorted(
            result.structure_activations.items(),
            key=lambda x: -x[1]
        )[:5]:  # Top 5
            bar = '█' * int(activation * 20)
            lines.append(f"    {name:25s} {activation:.3f} {bar}")
    
    return '\n'.join(lines)


def format_results_jsonl(results: List[NociceptorResult]) -> str:
    """Format results as JSON Lines."""
    lines = []
    for r in results:
        lines.append(json.dumps(r.to_dict()))
    return '\n'.join(lines)


def save_results(
    results: List[NociceptorResult],
    output_path: Path,
    format: str = 'jsonl',
):
    """Save results to file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == 'jsonl':
        content = format_results_jsonl(results)
    elif format == 'json':
        content = json.dumps([r.to_dict() for r in results], indent=2)
    else:
        raise ValueError(f"Unknown format: {format}")
    
    output_path.write_text(content)


# ============================================================================
# ASCII Visualization
# ============================================================================

def visualize_activation_ascii(
    result: NociceptorResult,
    width: int = 60,
) -> str:
    """Create ASCII visualization of structure activations."""
    lines = []
    lines.append("=" * width)
    lines.append(f" CNT: {result.cnt:.3f}  |  Dominant: {result.dominant_source or 'none'}")
    lines.append("=" * width)
    
    if not result.structure_activations:
        lines.append(" (no data)")
        return '\n'.join(lines)
    
    # Sort by activation level
    sorted_activations = sorted(
        result.structure_activations.items(),
        key=lambda x: -x[1]
    )
    
    max_name_len = max(len(name) for name, _ in sorted_activations)
    bar_width = width - max_name_len - 15
    
    for name, activation in sorted_activations:
        bar_filled = int(activation * bar_width)
        bar_empty = bar_width - bar_filled
        
        # Color coding (using ASCII characters)
        if activation > 0.6:
            char = '█'
        elif activation > 0.3:
            char = '▓'
        else:
            char = '░'
        
        bar = char * bar_filled + '·' * bar_empty
        
        active = '●' if activation > 0.2 else '○'
        lines.append(f" {active} {name:{max_name_len}s} [{bar}] {activation:.2f}")
    
    lines.append("=" * width)
    return '\n'.join(lines)


def visualize_timeseries_ascii(
    results: List[NociceptorResult],
    width: int = 60,
    height: int = 15,
) -> str:
    """Create ASCII time series plot of CNT."""
    if not results:
        return "(no data)"
    
    cnts = [r.cnt for r in results]
    times = [r.timestamp for r in results]
    
    # Normalize to height
    cnt_min, cnt_max = min(cnts), max(cnts)
    if cnt_max == cnt_min:
        cnt_max = cnt_min + 0.1
    
    lines = []
    lines.append(f" CNT over time (n={len(results)} steps)")
    lines.append("┌" + "─" * width + "┐")
    
    # Build plot
    plot = [[' ' for _ in range(width)] for _ in range(height)]
    
    for i, cnt in enumerate(cnts):
        x = int(i * (width - 1) / (len(cnts) - 1)) if len(cnts) > 1 else 0
        y = int((cnt - cnt_min) / (cnt_max - cnt_min) * (height - 1))
        y = height - 1 - y  # Flip vertical
        
        if 0 <= x < width and 0 <= y < height:
            plot[y][x] = '●'
    
    for row in plot:
        lines.append("│" + ''.join(row) + "│")
    
    lines.append("└" + "─" * width + "┘")
    lines.append(f" y: [{cnt_min:.2f}, {cnt_max:.2f}]  x: [{times[0]:.1f}s, {times[-1]:.1f}s]")
    
    return '\n'.join(lines)


# ============================================================================
# CLI Commands
# ============================================================================

def cmd_run(args):
    """Run a simulation scenario."""
    sim = NociceptiveSimulation()
    
    print(f"\n🦵 Running scenario: {args.scenario}")
    print(f"   Steps: {args.steps}, dt: {args.dt}s")
    print()
    
    results = sim.run_scenario(
        scenario=args.scenario,
        n_steps=args.steps,
        dt=args.dt,
        noise_level=args.noise,
    )
    
    # Print summary
    cnts = [r.cnt for r in results]
    print(f"📊 Results:")
    print(f"   CNT mean: {np.mean(cnts):.3f}")
    print(f"   CNT max:  {np.max(cnts):.3f}")
    print(f"   CNT min:  {np.min(cnts):.3f}")
    print()
    
    # Show final state
    if args.verbose:
        print(visualize_activation_ascii(results[-1]))
        print()
        print(visualize_timeseries_ascii(results))
    
    # Save if output specified
    if args.output:
        save_results(results, Path(args.output), format=args.format)
        print(f"\n💾 Saved to: {args.output}")


def cmd_info(args):
    """Display information about nociceptor structures."""
    system = KneeNociceptorSystem()
    info = system.get_structure_info()
    
    print("\n🦵 Knee Nociceptor Structures")
    print("=" * 70)
    print()
    
    for s in info:
        density_icon = {'dense': '███', 'moderate': '██░', 'sparse': '█░░'}[s['density']]
        print(f"  {s['name']}")
        print(f"    Key:          {s['key']}")
        print(f"    Grid shape:   {s['grid_shape']}")
        print(f"    Nociceptors:  {s['n_nociceptors']:,}")
        print(f"    Density:      {s['density']} {density_icon}")
        print(f"    CNT weight:   {s['weight']:.0%}")
        print(f"    OpenSim:      {s['opensim_proxy']}")
        if s['description']:
            print(f"    Description:  {s['description']}")
        print()
    
    print(f"  Total nociceptors: {system.total_nociceptors:,}")
    print()


def cmd_compare(args):
    """Compare multiple scenarios."""
    sim = NociceptiveSimulation()
    
    scenarios = args.scenarios.split(',')
    
    print(f"\n🔬 Comparing scenarios: {', '.join(scenarios)}")
    print("=" * 70)
    
    all_results = {}
    
    for scenario in scenarios:
        scenario = scenario.strip()
        if scenario not in SCENARIOS:
            print(f"  ⚠ Unknown scenario: {scenario}")
            continue
        
        results = sim.run_scenario(scenario, n_steps=args.steps, dt=args.dt)
        all_results[scenario] = results
        sim.clear_history()
        
        cnts = [r.cnt for r in results]
        print(f"\n  {SCENARIOS[scenario]['name']}:")
        print(f"    CNT mean: {np.mean(cnts):.3f}  max: {np.max(cnts):.3f}")
        
        # Dominant sources
        dominant_counts = {}
        for r in results:
            src = r.dominant_source or 'none'
            dominant_counts[src] = dominant_counts.get(src, 0) + 1
        
        top_dominant = sorted(dominant_counts.items(), key=lambda x: -x[1])[:3]
        print(f"    Dominant sources: {', '.join(f'{k}({v})' for k, v in top_dominant)}")


def cmd_transition(args):
    """Run a transition between scenarios."""
    sim = NociceptiveSimulation()
    
    print(f"\n🔄 Transition: {args.from_scenario} → {args.to_scenario}")
    print(f"   Total steps: {args.steps}, transition in first {args.transition_steps} steps")
    print()
    
    results = sim.run_transition(
        from_scenario=args.from_scenario,
        to_scenario=args.to_scenario,
        n_steps=args.steps,
        transition_steps=args.transition_steps,
        dt=args.dt,
    )
    
    # Visualize
    print(visualize_timeseries_ascii(results))
    
    if args.output:
        save_results(results, Path(args.output))
        print(f"\n💾 Saved to: {args.output}")


def cmd_live(args):
    """Run live simulation with continuous output."""
    import time
    
    sim = NociceptiveSimulation()
    
    print(f"\n🔴 Live simulation: {args.scenario}")
    print("   Press Ctrl+C to stop")
    print()
    
    step = 0
    try:
        while True:
            results = sim.run_scenario(
                args.scenario,
                n_steps=1,
                dt=args.dt,
            )
            result = results[0]
            
            # Clear screen (simple approach)
            print("\033[2J\033[H", end="")
            
            print(f"🦵 Nociceptive Simulation - Step {step}")
            print()
            print(visualize_activation_ascii(result))
            
            if len(sim.history) > 30:
                print()
                print(visualize_timeseries_ascii(sim.history[-30:]))
            
            step += 1
            time.sleep(args.dt)
            
    except KeyboardInterrupt:
        print("\n\nStopped.")


def cmd_scenarios(args):
    """List available scenarios."""
    print("\n📋 Available Scenarios")
    print("=" * 50)
    
    for key, config in SCENARIOS.items():
        print(f"\n  {key}")
        print(f"    {config['name']}")
        print(f"    {config['description']}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Nociceptive App - Spatial Nociceptor Simulation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s run normal --verbose
  %(prog)s run acl_injury --steps 100 --output results.jsonl
  %(prog)s compare normal,acl_injury,meniscus_overload
  %(prog)s info
  %(prog)s live normal
        """,
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command')
    
    # Run command
    run_parser = subparsers.add_parser('run', help='Run a simulation scenario')
    run_parser.add_argument('scenario', choices=list(SCENARIOS.keys()), help='Scenario to run')
    run_parser.add_argument('--steps', '-n', type=int, default=60, help='Number of steps')
    run_parser.add_argument('--dt', type=float, default=0.1, help='Time step (seconds)')
    run_parser.add_argument('--noise', type=float, default=0.05, help='Noise level')
    run_parser.add_argument('--output', '-o', help='Output file path')
    run_parser.add_argument('--format', choices=['jsonl', 'json'], default='jsonl')
    run_parser.add_argument('--verbose', '-v', action='store_true', help='Show visualizations')
    run_parser.set_defaults(func=cmd_run)
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show structure information')
    info_parser.set_defaults(func=cmd_info)
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare scenarios')
    compare_parser.add_argument('scenarios', help='Comma-separated scenario names')
    compare_parser.add_argument('--steps', '-n', type=int, default=60)
    compare_parser.add_argument('--dt', type=float, default=0.1)
    compare_parser.set_defaults(func=cmd_compare)
    
    # Transition command
    trans_parser = subparsers.add_parser('transition', help='Run transition between scenarios')
    trans_parser.add_argument('from_scenario', choices=list(SCENARIOS.keys()))
    trans_parser.add_argument('to_scenario', choices=list(SCENARIOS.keys()))
    trans_parser.add_argument('--steps', '-n', type=int, default=60)
    trans_parser.add_argument('--transition-steps', '-t', type=int, default=20)
    trans_parser.add_argument('--dt', type=float, default=0.1)
    trans_parser.add_argument('--output', '-o', help='Output file')
    trans_parser.set_defaults(func=cmd_transition)
    
    # Live command
    live_parser = subparsers.add_parser('live', help='Run live simulation')
    live_parser.add_argument('scenario', choices=list(SCENARIOS.keys()), nargs='?', default='normal')
    live_parser.add_argument('--dt', type=float, default=0.5)
    live_parser.set_defaults(func=cmd_live)
    
    # Scenarios command
    scenarios_parser = subparsers.add_parser('scenarios', help='List scenarios')
    scenarios_parser.set_defaults(func=cmd_scenarios)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    args.func(args)


if __name__ == '__main__':
    main()

