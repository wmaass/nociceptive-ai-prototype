#!/usr/bin/env python
"""
Visualize CNT Timeseries with Pain Phase Colorization

Creates a detailed timeseries plot showing CNT progression with
colorized areas based on pain phase model.

Usage:
    PYTHONPATH=. python scripts/visualize_cnt_timeseries.py \
        --data data/lifetime_simulation.json \
        --output plots/cnt_timeseries_phases.png
"""

import sys
import argparse
import json
from pathlib import Path
import numpy as np

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("⚠ Matplotlib not available")


def load_lifetime_data(json_path: str) -> list:
    """Load lifetime simulation data."""
    with open(json_path, 'r') as f:
        return json.load(f)


def create_timeseries_visualization(
    data: list,
    output_path: Path,
    title: str = "CNT Timeseries with Pain Phase Colorization",
):
    """
    Create timeseries visualization with phase colorization.
    
    Args:
        data: List of yearly data points
        output_path: Path to save plot
        title: Plot title
    """
    if not MATPLOTLIB_AVAILABLE:
        print("⚠ Matplotlib not available")
        return
    
    # Extract data
    ages = [d['age'] for d in data]
    mean_cnts = [d['mean_cnt'] for d in data]
    max_cnts = [d['max_cnt'] for d in data]
    min_cnts = [d['min_cnt'] for d in data]
    std_cnts = [d.get('std_cnt', 0.0) for d in data]  # Standard deviation
    phases = [d['dominant_phase'] for d in data]
    
    # Compute confidence intervals
    # Use std for 68% confidence (1 sigma) and 95% confidence (2 sigma)
    confidence_68_upper = [m + s for m, s in zip(mean_cnts, std_cnts)]
    confidence_68_lower = [m - s for m, s in zip(mean_cnts, std_cnts)]
    confidence_95_upper = [m + 2*s for m, s in zip(mean_cnts, std_cnts)]
    confidence_95_lower = [m - 2*s for m, s in zip(mean_cnts, std_cnts)]
    
    # Clip to valid range [0, 1]
    confidence_68_upper = [min(1.0, max(0.0, v)) for v in confidence_68_upper]
    confidence_68_lower = [min(1.0, max(0.0, v)) for v in confidence_68_lower]
    confidence_95_upper = [min(1.0, max(0.0, v)) for v in confidence_95_upper]
    confidence_95_lower = [min(1.0, max(0.0, v)) for v in confidence_95_lower]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Phase color mapping with transparency
    phase_colors = {
        'SAFE': ('green', 0.3),
        'ALARM': ('yellow', 0.4),
        'ADAPTATION': ('orange', 0.35),
        'SENSITIZED': ('red', 0.4),
        'IMPAIRMENT': ('darkred', 0.5),
    }
    
    # Phase thresholds (for continuous colorization)
    phase_thresholds = {
        'SAFE': (0.0, 0.3),
        'ADAPTATION': (0.3, 0.5),
        'SENSITIZED': (0.5, 0.7),
        'IMPAIRMENT': (0.7, 1.0),
    }
    
    # Create continuous timeseries (interpolate between data points)
    # For smoother visualization
    if len(ages) > 1:
        # Interpolate ages and CNT values
        age_range = np.linspace(ages[0], ages[-1], (ages[-1] - ages[0]) * 12)  # Monthly resolution
        cnt_interp = np.interp(age_range, ages, mean_cnts)
        
        # Interpolate confidence intervals
        conf_68_upper_interp = np.interp(age_range, ages, confidence_68_upper)
        conf_68_lower_interp = np.interp(age_range, ages, confidence_68_lower)
        conf_95_upper_interp = np.interp(age_range, ages, confidence_95_upper)
        conf_95_lower_interp = np.interp(age_range, ages, confidence_95_lower)
        
        # Determine phase for each interpolated point
        phase_interp = []
        for cnt_val in cnt_interp:
            if cnt_val < 0.3:
                phase_interp.append('SAFE')
            elif cnt_val < 0.5:
                phase_interp.append('ADAPTATION')
            elif cnt_val < 0.65:
                phase_interp.append('SENSITIZED')
            else:
                phase_interp.append('IMPAIRMENT')
    else:
        age_range = np.array(ages)
        cnt_interp = np.array(mean_cnts)
        conf_68_upper_interp = np.array(confidence_68_upper)
        conf_68_lower_interp = np.array(confidence_68_lower)
        conf_95_upper_interp = np.array(confidence_95_upper)
        conf_95_lower_interp = np.array(confidence_95_lower)
        phase_interp = phases
    
    # Plot background phase regions
    current_phase = None
    phase_start_idx = 0
    
    for i, phase in enumerate(phase_interp):
        if phase != current_phase:
            # Draw previous phase region
            if current_phase is not None and i > phase_start_idx:
                color, alpha = phase_colors.get(current_phase, ('gray', 0.2))
                ax.axvspan(
                    age_range[phase_start_idx],
                    age_range[i-1],
                    alpha=alpha,
                    color=color,
                    zorder=0,
                )
            current_phase = phase
            phase_start_idx = i
    
    # Draw final phase region
    if current_phase is not None:
        color, alpha = phase_colors.get(current_phase, ('gray', 0.2))
        ax.axvspan(
            age_range[phase_start_idx],
            age_range[-1],
            alpha=alpha,
            color=color,
            zorder=0,
        )
    
    # Knee replacement threshold for brick layers
    # Brick layers have higher pain tolerance and typically delay knee replacement
    # until very late (around age 88), corresponding to CNT ~0.720
    # At age 85: CNT = 0.7185, at age 88: CNT ≈ 0.7196, at age 90: CNT = 0.7203
    # Threshold set to 0.720 to cross at age 88-89
    KNEE_REPLACEMENT_THRESHOLD = 0.720
    
    # Find when threshold is first crossed
    replacement_start_age = None
    replacement_start_idx = None
    for i, cnt_val in enumerate(cnt_interp):
        if cnt_val >= KNEE_REPLACEMENT_THRESHOLD:
            replacement_start_age = age_range[i]
            replacement_start_idx = i
            break
    
    # Shade region above knee replacement threshold
    if replacement_start_age is not None:
        # Create a region from threshold crossing to end
        replacement_ages = age_range[replacement_start_idx:]
        replacement_cnts = cnt_interp[replacement_start_idx:]
        threshold_line = [KNEE_REPLACEMENT_THRESHOLD] * len(replacement_ages)
        
        # Fill region above threshold
        ax.fill_between(
            replacement_ages,
            threshold_line,
            [1.0] * len(replacement_ages),  # Fill to top of plot
            alpha=0.3,
            color='darkred',
            edgecolor='red',
            linewidth=2,
            linestyle='--',
            label='Knee Replacement Required',
            zorder=2,
            hatch='///',  # Diagonal stripes for emphasis
        )
        
        # Add threshold line
        ax.axhline(
            y=KNEE_REPLACEMENT_THRESHOLD,
            color='red',
            linestyle='--',
            linewidth=3,
            alpha=0.8,
            label=f'Knee Replacement Threshold (CNT = {KNEE_REPLACEMENT_THRESHOLD})',
            zorder=3,
        )
        
        # Add annotation at threshold crossing
        if replacement_start_age <= ages[-1]:
            ax.annotate(
                f'[!] Knee Replacement\nRecommended\nAge {int(replacement_start_age)}',
                xy=(replacement_start_age, KNEE_REPLACEMENT_THRESHOLD),
                xytext=(replacement_start_age + 5, KNEE_REPLACEMENT_THRESHOLD + 0.15),
                fontsize=12,
                fontweight='bold',
                color='darkred',
                bbox=dict(
                    boxstyle='round,pad=1.0',
                    facecolor='yellow',
                    edgecolor='red',
                    linewidth=3,
                    alpha=0.95
                ),
                arrowprops=dict(
                    arrowstyle='->',
                    connectionstyle='arc3,rad=0.2',
                    color='darkred',
                    lw=2.5
                ),
                zorder=6,
            )
    else:
        # Threshold not reached, but still show the line
        ax.axhline(
            y=KNEE_REPLACEMENT_THRESHOLD,
            color='red',
            linestyle='--',
            linewidth=2,
            alpha=0.5,
            label=f'Knee Replacement Threshold (CNT = {KNEE_REPLACEMENT_THRESHOLD})',
            zorder=3,
        )
    
    # Plot confidence bands (95% and 68%)
    # 95% confidence band (2 sigma) - lighter, outer band
    ax.fill_between(
        age_range, 
        conf_95_lower_interp, 
        conf_95_upper_interp, 
        alpha=0.15, 
        color='blue', 
        label='95% Confidence Interval (2σ)',
        zorder=0,
    )
    
    # 68% confidence band (1 sigma) - darker, inner band
    ax.fill_between(
        age_range,
        conf_68_lower_interp,
        conf_68_upper_interp,
        alpha=0.25,
        color='blue',
        label='68% Confidence Interval (1σ)',
        zorder=1,
    )
    
    # Plot CNT timeseries (main curve)
    ax.plot(age_range, cnt_interp, 'k-', linewidth=3, label='Mean CNT (Pain-like Signal)', zorder=4)
    
    # Plot data points with phase colors and error bars
    for i, (age, cnt, phase, std) in enumerate(zip(ages, mean_cnts, phases, std_cnts)):
        color, _ = phase_colors.get(phase, ('gray', 0.3))
        # Plot point
        ax.plot(age, cnt, 'o', markersize=10, color=color, 
                markeredgecolor='black', markeredgewidth=2, zorder=5,
                label=phase if i == 0 or phases[i-1] != phase else '')
        # Add error bars (1 sigma)
        ax.errorbar(age, cnt, yerr=std, fmt='none', color=color, 
                   capsize=5, capthick=2, elinewidth=2, alpha=0.7, zorder=4)
    
    # Add min-max range as additional context (lighter)
    ax.fill_between(ages, min_cnts, max_cnts, alpha=0.1, color='gray', 
                    label='Observed Range (min-max)', zorder=0, linestyle='--')
    
    # Add phase threshold lines
    for phase_name, (low, high) in phase_thresholds.items():
        if low > 0:
            ax.axhline(y=low, color='gray', linestyle='--', linewidth=1, alpha=0.5, zorder=1)
        if high < 1.0:
            ax.axhline(y=high, color='gray', linestyle='--', linewidth=1, alpha=0.5, zorder=1)
    
    # Add phase labels on right side
    y_positions = {
        'SAFE': 0.15,
        'ADAPTATION': 0.4,
        'SENSITIZED': 0.6,
        'IMPAIRMENT': 0.85,
    }
    
    for phase_name, (color, alpha) in phase_colors.items():
        if phase_name in y_positions:
            ax.text(ages[-1] + 1, y_positions[phase_name], phase_name,
                   fontsize=12, fontweight='bold', color=color,
                   verticalalignment='center',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                            edgecolor=color, linewidth=2, alpha=0.9))
    
    # Formatting
    ax.set_xlabel('Age (years)', fontsize=14, fontweight='bold')
    ax.set_ylabel('CNT (Computational Nociceptive Trace)', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_xlim(ages[0] - 2, ages[-1] + 5)
    ax.set_ylim(0, 1.0)
    
    # Add legend
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    
    # Add annotations for key transitions
    for i in range(1, len(phases)):
        if phases[i] != phases[i-1]:
            # Phase transition
            transition_age = ages[i]
            transition_cnt = mean_cnts[i]
            ax.annotate(
                f"{phases[i-1]} → {phases[i]}\nAge {transition_age}",
                xy=(transition_age, transition_cnt),
                xytext=(10, 20),
                textcoords='offset points',
                fontsize=9,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.8),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', color='black'),
                zorder=4,
            )
    
    # Add statistics box with confidence info
    avg_std = np.mean(std_cnts)
    max_std = np.max(std_cnts)
    
    # Calculate years in knee replacement zone
    years_in_replacement_zone = 0
    if replacement_start_age is not None:
        years_in_replacement_zone = ages[-1] - replacement_start_age
    
    stats_text = (
        f"Total Increase: {mean_cnts[-1] - mean_cnts[0]:.3f}\n"
        f"Peak CNT: {max(max_cnts):.3f}\n"
        f"Years Worked: {data[-1]['years_worked']}\n"
        f"Final Phase: {phases[-1]}\n"
        f"Avg Uncertainty: ±{avg_std:.3f}\n"
        f"Max Uncertainty: ±{max_std:.3f}"
    )
    
    if replacement_start_age is not None:
        stats_text += f"\n\n[!] Knee Replacement:\n"
        stats_text += f"  Age at threshold: {int(replacement_start_age)}\n"
        stats_text += f"  Years above threshold: {years_in_replacement_zone:.1f}"
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
           family='monospace')
    
    plt.tight_layout()
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"✓ Timeseries visualization saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize CNT timeseries with pain phase colorization"
    )
    parser.add_argument(
        "--data",
        default="data/lifetime_simulation.json",
        help="Input JSON file with lifetime simulation data",
    )
    parser.add_argument(
        "--output",
        default="plots/cnt_timeseries_phases.png",
        help="Output path for visualization",
    )
    parser.add_argument(
        "--title",
        default="CNT Timeseries: Brick Layer Lifetime Pain Progression",
        help="Plot title",
    )
    
    args = parser.parse_args()
    
    # Load data
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"✗ Data file not found: {data_path}")
        print("  Run: PYTHONPATH=. python scripts/simulate_lifetime_pain.py")
        return
    
    print(f"Loading data from: {data_path}")
    data = load_lifetime_data(str(data_path))
    print(f"  Loaded {len(data)} data points")
    
    # Create visualization
    create_timeseries_visualization(
        data,
        Path(args.output),
        title=args.title,
    )


if __name__ == "__main__":
    main()

