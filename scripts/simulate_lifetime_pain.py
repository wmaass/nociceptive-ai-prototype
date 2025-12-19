#!/usr/bin/env python
"""
Simulate Pain Increase Over Lifetime for a Brick Layer

Models cumulative knee damage from occupational stress:
- Repetitive kneeling (meniscus damage)
- Heavy lifting (overload)
- Age-related degeneration (OA)
- Cumulative microtrauma

Usage:
    PYTHONPATH=. python scripts/simulate_lifetime_pain.py
"""

import sys
from pathlib import Path
import numpy as np
from datetime import datetime, timedelta
import json

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dkt.providers import resolve_provider
from dkt.config import ScenarioConfig
from nociceptive_prototype.nfm.cnt_model import CNTModel
from nociceptive_prototype.amm.memory import EpisodicMemory
from nociceptive_prototype.nfm.phase_model import PhaseDetector
from nociceptive_prototype.dkt.simulator import DigitalKneeTwin

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class LifetimeSimulator:
    """Simulates knee pain progression over a lifetime."""
    
    def __init__(self, provider=None):
        self.provider = provider or resolve_provider("opensim_nociceptor", data_dir="data")
        self.twin = DigitalKneeTwin(provider=self.provider)
        self.memory = EpisodicMemory(data_dir=Path("nociceptive_prototype/data"))
        self.cnt_model = CNTModel(memory=self.memory)
        self.phase_detector = PhaseDetector()
    
    def create_age_scenario(self, age: int, years_worked: int) -> ScenarioConfig:
        """
        Create scenario based on age and work history.
        
        Brick layer specific damage:
        - Young (20-30): Low damage, occasional overload
        - Mid-career (30-50): Cumulative meniscus damage, increased load
        - Late career (50-65): OA development, high cumulative stress
        - Retirement (65+): Continued OA progression
        """
        # Base values from normal scenario
        base_stress = 0.34
        base_strain = 0.27
        base_shear = 0.11
        
        base_load = 1.0
        base_instability = 0.0
        
        # Age-related OA progression
        # Starts at 30, accelerates after 65, continues into old age
        # OA progression should accelerate with age (not slow down)
        # Biologically: OA is progressive and accelerates with age due to:
        # - Cumulative joint wear
        # - Reduced repair capacity
        # - Inflammatory cascades
        if age < 65:
            age_factor = max(0, (age - 30) / 35.0)  # Gradual increase 30-65
        else:
            # Accelerated progression after 65 (retirement age, but OA continues)
            # OA should accelerate exponentially with age - more aggressive in later years
            # Strong quadratic acceleration starting immediately after 65 to ensure gradient increases
            years_post_65 = age - 65
            # Linear + strong quadratic terms: gradient should increase with age
            # Quadratic term starts strong immediately to prevent gradient decrease
            # This models biological reality: OA progression accelerates with age
            age_factor = 1.0 + years_post_65 / 12.0 + (years_post_65 / 15.0) ** 2 * 1.5  # Stronger, earlier quadratic
        oa_load = 0.34 * age_factor  # OA increases load sensitivity (increased from 0.33)
        
        # Occupational stress (brick laying specific)
        if years_worked > 0:
            # Repetitive kneeling → meniscus damage
            # Continue accumulating even after retirement (lifelong damage)
            max_work_years = 50  # Typical career length
            if years_worked <= max_work_years:
                kneeling_damage = min(0.4, years_worked * 0.008)  # Max 40% at 50 years
            else:
                # After retirement, damage persists but doesn't increase from work
                kneeling_damage = 0.4 + (years_worked - max_work_years) * 0.002  # Slow continued increase
            
            # Heavy lifting → overload (only during working years)
            # After retirement, lifting stress is maintained but OA makes existing damage more sensitive
            if years_worked <= max_work_years:
                lifting_stress = min(0.3, years_worked * 0.006)  # Max 30% at 50 years
            else:
                # Maintained but OA progression makes it more impactful
                lifting_stress = 0.3 + (age - 65) * 0.002  # Slight increase due to OA sensitivity
            
            # Cumulative microtrauma (continues to accumulate)
            # Damage should continue accumulating even after retirement - no hard cap
            # Existing damage compounds with age-related OA (damage begets damage)
            if years_worked <= 50:
                cumulative_damage = years_worked * 0.013  # During working years
            else:
                # After retirement: damage continues to accumulate due to OA progression
                # and existing damage compounding (no cap - damage continues)
                base_damage = 50 * 0.013  # Damage accumulated during work (0.65)
                post_retirement_years = years_worked - 50
                # Continued accumulation: OA makes existing damage more impactful
                # Age-related compounding: damage accelerates with age (quadratic)
                years_post_65 = age - 65
                age_compounding_linear = years_post_65 * 0.006  # Linear compounding
                age_compounding_quad = (years_post_65 / 20.0) ** 2 * 0.15  # Quadratic compounding
                cumulative_damage = base_damage + post_retirement_years * 0.012 + age_compounding_linear + age_compounding_quad
        else:
            kneeling_damage = 0.0
            lifting_stress = 0.0
            cumulative_damage = 0.0
        
        # Combine factors
        # Increased contribution of cumulative damage to accelerate progression
        total_load = base_load + oa_load + lifting_stress + cumulative_damage * 0.35  # Increased from 0.3
        instability = kneeling_damage * 0.5  # Meniscus damage causes instability
        
        # Scale stress/strain/shear based on damage
        # More aggressive scaling to reach threshold at age 88
        stress_mult = 1.0 + total_load * 0.32 + cumulative_damage * 0.22  # Increased from 0.3, 0.2
        strain_mult = 1.0 + kneeling_damage * 0.42 + instability * 0.32  # Increased from 0.4, 0.3
        shear_mult = 1.0 + instability * 0.52 + lifting_stress * 0.22  # Increased from 0.5, 0.2
        
        return ScenarioConfig(
            name=f"brick_layer_age_{age}",
            stress_base=base_stress * stress_mult,
            stress_gain=0.23 * stress_mult,
            strain_base=base_strain * strain_mult,
            strain_gain=0.17 * strain_mult,
            shear_base=base_shear * shear_mult,
            shear_gain=0.09 * shear_mult,
            load_factor=min(2.0, total_load),  # Cap at 2x
            instability=min(0.5, instability),
            steps=101,
            duration_s=1.0,
        )
    
    def simulate_year(
        self,
        age: int,
        years_worked: int,
        patient_id: str = "BRICK_LAYER_001",
    ) -> dict:
        """Simulate one year of work."""
        scenario = self.create_age_scenario(age, years_worked)
        
        # Simulate multiple work days (sample 12 months)
        monthly_cnts = []
        monthly_phases = []
        
        for month in range(12):
            # Vary load slightly by month (seasonal work variation)
            seasonal_factor = 1.0 + 0.1 * np.sin(month * np.pi / 6)  # ±10% variation
            # Create new scenario with seasonal variation (scenario is frozen)
            monthly_scenario = ScenarioConfig(
                name=scenario.name,
                stress_base=scenario.stress_base,
                stress_gain=scenario.stress_gain,
                strain_base=scenario.strain_base,
                strain_gain=scenario.strain_gain,
                shear_base=scenario.shear_base,
                shear_gain=scenario.shear_gain,
                load_factor=min(2.0, scenario.load_factor * seasonal_factor),
                instability=scenario.instability,
                steps=scenario.steps,
                duration_s=scenario.duration_s,
            )
            
            # Create custom simulation with scenario config
            # We need to use the provider directly since scenario doesn't exist in SCENARIOS
            provider_output = self.provider.generate(
                monthly_scenario,
                steps=101,
                duration_s=1.0,
                seed=42 + month,
                patient_id=patient_id,
            )
            
            # Create simulation result manually
            from dkt.models import SimulationResult
            simulation = SimulationResult(
                scenario=monthly_scenario.name,
                patient_id=patient_id,
                context=provider_output.context or {},
                frames=provider_output.frames,
            )
            
            # Evaluate CNT
            event = self.cnt_model.evaluate(simulation)
            self.memory.append(event)
            
            # Extract CNT sequence for phase detection
            cnt_sequence = self._extract_cnt_sequence(simulation)
            if cnt_sequence and len(cnt_sequence['cnts']) > 1:
                phases = self.phase_detector.detect_phases(
                    cnt_sequence['cnts'],
                    cnt_sequence['times']
                )
                if phases:
                    monthly_phases.append(phases[-1].phase.name)
            
            monthly_cnts.append(event.cnt)
        
        # Determine phase based on mean CNT for the year (more appropriate for lifetime progression)
        mean_cnt = np.mean(monthly_cnts)
        if mean_cnt < 0.2:
            dominant_phase = 'SAFE'
        elif mean_cnt < 0.3:
            dominant_phase = 'SAFE'  # Still safe, but elevated
        elif mean_cnt < 0.5:
            dominant_phase = 'ADAPTATION'  # Elevated but manageable
        elif mean_cnt < 0.65:  # Adjusted threshold to allow IMPAIRMENT
            dominant_phase = 'SENSITIZED'  # High, chronic pain-like
        else:
            dominant_phase = 'IMPAIRMENT'  # Very high, movement restriction
        
        return {
            'age': age,
            'years_worked': years_worked,
            'mean_cnt': mean_cnt,
            'max_cnt': np.max(monthly_cnts),
            'min_cnt': np.min(monthly_cnts),
            'std_cnt': np.std(monthly_cnts),
            'dominant_phase': dominant_phase,
            'scenario': scenario,
        }
    
    def _extract_cnt_sequence(self, simulation):
        """Extract CNT sequence from simulation."""
        context = simulation.context
        if 'nociceptor_results' in context:
            nociceptor_results = context['nociceptor_results']
            if nociceptor_results:
                cnts = [r.get('cnt', 0.0) for r in nociceptor_results]
                times = [r.get('timestamp', i * 0.01) for i, r in enumerate(nociceptor_results)]
                return {'cnts': np.array(cnts), 'times': np.array(times)}
        return None
    
    def simulate_lifetime(
        self,
        start_age: int = 20,
        end_age: int = 70,
        start_work_age: int = 20,
        patient_id: str = "BRICK_LAYER_001",
        sample_years: int = 5,  # Sample every N years
    ) -> list:
        """
        Simulate lifetime progression.
        
        Args:
            start_age: Starting age
            end_age: Ending age
            start_work_age: Age when work started
            patient_id: Patient identifier
            sample_years: Sample every N years (to speed up)
        """
        results = []
        
        print(f"\n{'='*70}")
        print(f"Lifetime Pain Simulation: Brick Layer")
        print(f"{'='*70}")
        print(f"Age range: {start_age} - {end_age}")
        print(f"Work started: {start_work_age}")
        print(f"Sampling: Every {sample_years} years\n")
        
        for age in range(start_age, end_age + 1, sample_years):
            years_worked = max(0, age - start_work_age)
            
            print(f"Simulating age {age} (worked {years_worked} years)...", end=" ", flush=True)
            
            try:
                result = self.simulate_year(age, years_worked, patient_id)
                results.append(result)
                print(f"✓ CNT: {result['mean_cnt']:.3f} (phase: {result['dominant_phase']})")
            except Exception as e:
                print(f"✗ Error: {e}")
                continue
        
        return results
    
    def visualize_lifetime(self, results: list, output_path: Path = None):
        """Visualize lifetime pain progression."""
        if not MATPLOTLIB_AVAILABLE:
            print("⚠ Matplotlib not available, skipping visualization")
            return
        
        if not results:
            print("⚠ No results to visualize")
            return
        
        ages = [r['age'] for r in results]
        mean_cnts = [r['mean_cnt'] for r in results]
        max_cnts = [r['max_cnt'] for r in results]
        min_cnts = [r['min_cnt'] for r in results]
        years_worked = [r['years_worked'] for r in results]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot 1: CNT over age
        ax1 = axes[0]
        ax1.plot(ages, mean_cnts, 'b-', linewidth=2, label='Mean CNT', marker='o')
        ax1.fill_between(ages, min_cnts, max_cnts, alpha=0.3, color='blue', label='CNT Range')
        
        # Add phase regions with better visualization
        phase_colors = {
            'SAFE': 'green',
            'ALARM': 'yellow',
            'ADAPTATION': 'orange',
            'SENSITIZED': 'red',
            'IMPAIRMENT': 'darkred',
        }
        
        # Draw phase bands
        for i in range(len(results) - 1):
            phase = results[i]['dominant_phase']
            color = phase_colors.get(phase, 'gray')
            age_span = (ages[i+1] - ages[i]) / 2
            ax1.axvspan(ages[i] - age_span, ages[i] + age_span, alpha=0.15, color=color)
        
        # Add phase labels
        phase_y_pos = 0.95
        for phase_name, color in phase_colors.items():
            if any(r['dominant_phase'] == phase_name for r in results):
                ax1.text(0.02, phase_y_pos, phase_name, transform=ax1.transAxes,
                        color=color, fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                phase_y_pos -= 0.05
        
        ax1.set_xlabel('Age (years)', fontsize=12)
        ax1.set_ylabel('CNT (Pain-like Signal)', fontsize=12)
        ax1.set_title('Knee Pain Progression Over Lifetime - Brick Layer', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper left')
        ax1.set_ylim(0, 1.0)
        
        # Add annotations
        for i, result in enumerate(results):
            if result['mean_cnt'] > 0.5:
                ax1.annotate(
                    f"Age {result['age']}\n{result['dominant_phase']}",
                    xy=(ages[i], mean_cnts[i]),
                    xytext=(10, 10),
                    textcoords='offset points',
                    fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                )
        
        # Plot 2: Damage factors
        ax2 = axes[1]
        
        # Calculate damage components
        oa_progression = [max(0, (age - 30) / 35.0) * 0.2 for age in ages]
        kneeling_damage = [min(0.4, yw * 0.008) for yw in years_worked]
        lifting_stress = [min(0.3, yw * 0.006) for yw in years_worked]
        cumulative = [min(0.5, yw * 0.01) for yw in years_worked]
        
        ax2.plot(ages, oa_progression, 'r--', label='OA Progression', linewidth=2)
        ax2.plot(ages, kneeling_damage, 'b--', label='Meniscus (Kneeling)', linewidth=2)
        ax2.plot(ages, lifting_stress, 'g--', label='Overload (Lifting)', linewidth=2)
        ax2.plot(ages, cumulative, 'm--', label='Cumulative Damage', linewidth=2)
        
        ax2.set_xlabel('Age (years)', fontsize=12)
        ax2.set_ylabel('Damage Factor', fontsize=12)
        ax2.set_title('Damage Components Over Time', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper left')
        ax2.set_ylim(0, 0.6)
        
        plt.tight_layout()
        
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Visualization saved to: {output_path}")
        else:
            output_path = Path("plots/lifetime_pain_progression.png")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Visualization saved to: {output_path}")
        
        plt.close()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Simulate lifetime knee pain for a brick layer"
    )
    parser.add_argument(
        "--start-age",
        type=int,
        default=20,
        help="Starting age (default: 20)",
    )
    parser.add_argument(
        "--end-age",
        type=int,
        default=70,
        help="Ending age (default: 70)",
    )
    parser.add_argument(
        "--start-work",
        type=int,
        default=20,
        help="Age when work started (default: 20)",
    )
    parser.add_argument(
        "--sample-years",
        type=int,
        default=5,
        help="Sample every N years (default: 5)",
    )
    parser.add_argument(
        "--output",
        default="plots/lifetime_pain_progression.png",
        help="Output path for visualization",
    )
    parser.add_argument(
        "--json-output",
        default="data/lifetime_simulation.json",
        help="Output path for JSON data",
    )
    
    args = parser.parse_args()
    
    # Initialize simulator
    simulator = LifetimeSimulator()
    
    # Run simulation
    results = simulator.simulate_lifetime(
        start_age=args.start_age,
        end_age=args.end_age,
        start_work_age=args.start_work,
        sample_years=args.sample_years,
    )
    
    # Save results
    if args.json_output:
        output_path = Path(args.json_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to JSON-serializable format
        json_results = []
        for r in results:
            json_results.append({
                'age': r['age'],
                'years_worked': r['years_worked'],
                'mean_cnt': float(r['mean_cnt']),
                'max_cnt': float(r['max_cnt']),
                'min_cnt': float(r['min_cnt']),
                'std_cnt': float(r['std_cnt']),
                'dominant_phase': r['dominant_phase'],
                'load_factor': float(r['scenario'].load_factor),
                'instability': float(r['scenario'].instability),
            })
        
        with open(output_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        print(f"\n✓ Results saved to: {output_path}")
    
    # Visualize
    simulator.visualize_lifetime(results, Path(args.output))
    
    # Print summary
    if results:
        print(f"\n{'='*70}")
        print("Lifetime Summary")
        print(f"{'='*70}")
        print(f"Age {results[0]['age']}: CNT = {results[0]['mean_cnt']:.3f} ({results[0]['dominant_phase']})")
        print(f"Age {results[-1]['age']}: CNT = {results[-1]['mean_cnt']:.3f} ({results[-1]['dominant_phase']})")
        print(f"Total increase: {results[-1]['mean_cnt'] - results[0]['mean_cnt']:.3f}")
        print(f"Peak CNT: {max(r['max_cnt'] for r in results):.3f}")
    else:
        print("\n⚠ No results to summarize")


if __name__ == "__main__":
    main()

