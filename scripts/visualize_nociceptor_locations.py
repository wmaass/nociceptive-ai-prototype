#!/usr/bin/env python
"""
Visualize Nociceptor Locations in the Knee

Creates an anatomical diagram showing where nociceptor arrays are located
in the knee joint.

Usage:
    PYTHONPATH=. python scripts/visualize_nociceptor_locations.py
"""

import sys
from pathlib import Path
import numpy as np

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Ellipse, Rectangle, FancyBboxPatch, FancyArrowPatch
    from matplotlib.collections import PatchCollection
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("⚠ Matplotlib not available")

from nociceptive_prototype.nfm.spatial_nociceptors import KNEE_STRUCTURE_CONFIGS


def create_knee_diagram(output_path: Path, title: str = "Knee Nociceptor Locations"):
    """
    Create an anatomical diagram of the knee showing nociceptor array locations.
    
    Shows:
    - Joint capsule (wrapping around joint)
    - Fat pad (Hoffa's, behind patella)
    - Ligaments (ACL, PCL, MCL, LCL)
    - Subchondral bone (medial and lateral tibial plateaus)
    - Periosteum (bone surfaces)
    """
    if not MATPLOTLIB_AVAILABLE:
        print("⚠ Matplotlib not available")
        return
    
    # Create figure with two views: sagittal (side) and coronal (front)
    fig = plt.figure(figsize=(16, 10))
    
    # ========================================================================
    # Sagittal View (Side View)
    # ========================================================================
    ax1 = plt.subplot(1, 2, 1)
    ax1.set_xlim(-1, 5)
    ax1.set_ylim(-1, 5)
    ax1.set_aspect('equal')
    ax1.axis('off')
    ax1.set_title('Sagittal View (Side)', fontsize=14, fontweight='bold', pad=20)
    
    # Draw femur (thigh bone) - top
    femur = FancyBboxPatch(
        (1.5, 3.5), 2.5, 1.0,
        boxstyle="round,pad=0.1",
        facecolor='lightgray',
        edgecolor='black',
        linewidth=2,
        alpha=0.7
    )
    ax1.add_patch(femur)
    ax1.text(2.75, 4.0, 'Femur', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Draw tibia (shin bone) - bottom
    tibia = FancyBboxPatch(
        (1.8, 0.5), 2.0, 1.5,
        boxstyle="round,pad=0.1",
        facecolor='lightgray',
        edgecolor='black',
        linewidth=2,
        alpha=0.7
    )
    ax1.add_patch(tibia)
    ax1.text(2.8, 1.25, 'Tibia', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Draw patella (kneecap) - front
    patella = Ellipse(
        (3.2, 2.5), 0.8, 1.2,
        angle=0,
        facecolor='lightblue',
        edgecolor='darkblue',
        linewidth=2,
        alpha=0.7
    )
    ax1.add_patch(patella)
    ax1.text(3.2, 2.5, 'Patella', ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Draw joint capsule (wrapping around joint) - RED
    capsule_outer = Ellipse(
        (2.5, 2.5), 2.2, 2.8,
        angle=0,
        facecolor='none',
        edgecolor='red',
        linewidth=4,
        linestyle='--',
        alpha=0.8,
        label='Joint Capsule\n(Dense Innervation)'
    )
    ax1.add_patch(capsule_outer)
    
    # Add nociceptor dots on capsule
    capsule_angles = np.linspace(0, 2*np.pi, 20)
    for angle in capsule_angles:
        x = 2.5 + 1.1 * np.cos(angle)
        y = 2.5 + 1.4 * np.sin(angle)
        dot = Circle((x, y), 0.05, facecolor='red', edgecolor='darkred', linewidth=1)
        ax1.add_patch(dot)
    
    # Draw fat pad (Hoffa's) - behind patella - ORANGE
    fat_pad = Ellipse(
        (2.8, 2.3), 0.6, 0.8,
        angle=-15,
        facecolor='orange',
        edgecolor='darkorange',
        linewidth=2,
        alpha=0.6,
        label="Hoffa's Fat Pad\n(Very Dense Innervation)"
    )
    ax1.add_patch(fat_pad)
    
    # Add nociceptor grid pattern in fat pad
    for i in range(4):
        for j in range(3):
            x = 2.6 + i * 0.15
            y = 2.1 + j * 0.2
            dot = Circle((x, y), 0.03, facecolor='darkorange', edgecolor='none', alpha=0.8)
            ax1.add_patch(dot)
    
    # Draw ACL (Anterior Cruciate Ligament) - from back-top to front-bottom - BLUE
    acl_start = (2.0, 3.2)
    acl_end = (3.0, 1.8)
    acl_line = FancyArrowPatch(
        acl_start, acl_end,
        arrowstyle='->',
        mutation_scale=20,
        color='blue',
        linewidth=3,
        alpha=0.8,
        label='ACL\n(Moderate Innervation)'
    )
    ax1.add_patch(acl_line)
    
    # Add nociceptor dots along ACL
    for t in np.linspace(0, 1, 8):
        x = acl_start[0] + t * (acl_end[0] - acl_start[0])
        y = acl_start[1] + t * (acl_end[1] - acl_start[1])
        dot = Circle((x, y), 0.04, facecolor='blue', edgecolor='darkblue', linewidth=1)
        ax1.add_patch(dot)
    
    # Draw PCL (Posterior Cruciate Ligament) - from front-top to back-bottom - GREEN
    pcl_start = (3.0, 3.2)
    pcl_end = (2.0, 1.8)
    pcl_line = FancyArrowPatch(
        pcl_start, pcl_end,
        arrowstyle='->',
        mutation_scale=20,
        color='green',
        linewidth=3,
        alpha=0.8,
        label='PCL\n(Moderate Innervation)'
    )
    ax1.add_patch(pcl_line)
    
    # Add nociceptor dots along PCL
    for t in np.linspace(0, 1, 8):
        x = pcl_start[0] + t * (pcl_end[0] - pcl_start[0])
        y = pcl_start[1] + t * (pcl_end[1] - pcl_start[1])
        dot = Circle((x, y), 0.04, facecolor='green', edgecolor='darkgreen', linewidth=1)
        ax1.add_patch(dot)
    
    # Draw subchondral bone (tibial plateaus) - PURPLE
    # Medial plateau
    medial_plateau = Ellipse(
        (2.0, 1.0), 0.6, 0.3,
        angle=0,
        facecolor='purple',
        edgecolor='darkviolet',
        linewidth=2,
        alpha=0.5,
        label='Subchondral Bone\n(Moderate Innervation)'
    )
    ax1.add_patch(medial_plateau)
    
    # Lateral plateau
    lateral_plateau = Ellipse(
        (3.6, 1.0), 0.6, 0.3,
        angle=0,
        facecolor='purple',
        edgecolor='darkviolet',
        linewidth=2,
        alpha=0.5
    )
    ax1.add_patch(lateral_plateau)
    
    # Add nociceptor grid on plateaus
    for plateau_x in [2.0, 3.6]:
        for i in range(4):
            for j in range(2):
                x = plateau_x - 0.25 + i * 0.15
                y = 0.9 + j * 0.15
                dot = Circle((x, y), 0.03, facecolor='darkviolet', edgecolor='none', alpha=0.7)
                ax1.add_patch(dot)
    
    # Draw periosteum (bone surfaces) - CYAN
    # Periosteum on femur
    periosteum_femur = Rectangle(
        (1.5, 3.5), 2.5, 0.2,
        facecolor='cyan',
        edgecolor='darkcyan',
        linewidth=1,
        alpha=0.4,
        label='Periosteum\n(Sparse Innervation)'
    )
    ax1.add_patch(periosteum_femur)
    
    # Periosteum on tibia
    periosteum_tibia = Rectangle(
        (1.8, 0.5), 2.0, 0.2,
        facecolor='cyan',
        edgecolor='darkcyan',
        linewidth=1,
        alpha=0.4
    )
    ax1.add_patch(periosteum_tibia)
    
    # Add nociceptor dots on periosteum
    for x in np.linspace(1.6, 3.9, 8):
        dot1 = Circle((x, 3.6), 0.02, facecolor='darkcyan', edgecolor='none', alpha=0.6)
        dot2 = Circle((x, 0.6), 0.02, facecolor='darkcyan', edgecolor='none', alpha=0.6)
        ax1.add_patch(dot1)
        ax1.add_patch(dot2)
    
    # ========================================================================
    # Coronal View (Front View)
    # ========================================================================
    ax2 = plt.subplot(1, 2, 2)
    ax2.set_xlim(-1, 5)
    ax2.set_ylim(-1, 5)
    ax2.set_aspect('equal')
    ax2.axis('off')
    ax2.set_title('Coronal View (Front)', fontsize=14, fontweight='bold', pad=20)
    
    # Draw femur (thigh bone) - top
    femur2 = FancyBboxPatch(
        (1.0, 3.5), 3.0, 1.0,
        boxstyle="round,pad=0.1",
        facecolor='lightgray',
        edgecolor='black',
        linewidth=2,
        alpha=0.7
    )
    ax2.add_patch(femur2)
    ax2.text(2.5, 4.0, 'Femur', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Draw tibia (shin bone) - bottom
    tibia2 = FancyBboxPatch(
        (1.2, 0.5), 2.6, 1.5,
        boxstyle="round,pad=0.1",
        facecolor='lightgray',
        edgecolor='black',
        linewidth=2,
        alpha=0.7
    )
    ax2.add_patch(tibia2)
    ax2.text(2.5, 1.25, 'Tibia', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Draw patella (kneecap) - front center
    patella2 = Ellipse(
        (2.5, 2.8), 0.6, 0.8,
        angle=0,
        facecolor='lightblue',
        edgecolor='darkblue',
        linewidth=2,
        alpha=0.7
    )
    ax2.add_patch(patella2)
    ax2.text(2.5, 2.8, 'Patella', ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Draw joint capsule (wrapping around joint) - RED
    capsule_outer2 = Ellipse(
        (2.5, 2.5), 2.8, 2.2,
        angle=0,
        facecolor='none',
        edgecolor='red',
        linewidth=4,
        linestyle='--',
        alpha=0.8
    )
    ax2.add_patch(capsule_outer2)
    
    # Add nociceptor dots on capsule
    capsule_angles2 = np.linspace(0, 2*np.pi, 20)
    for angle in capsule_angles2:
        x = 2.5 + 1.4 * np.cos(angle)
        y = 2.5 + 1.1 * np.sin(angle)
        dot = Circle((x, y), 0.05, facecolor='red', edgecolor='darkred', linewidth=1)
        ax2.add_patch(dot)
    
    # Draw MCL (Medial Collateral Ligament) - left side - MAGENTA
    mcl_start = (1.2, 3.0)
    mcl_end = (1.2, 1.5)
    mcl_line = FancyArrowPatch(
        mcl_start, mcl_end,
        arrowstyle='->',
        mutation_scale=20,
        color='magenta',
        linewidth=3,
        alpha=0.8,
        label='MCL\n(Moderate Innervation)'
    )
    ax2.add_patch(mcl_line)
    
    # Add nociceptor dots along MCL
    for t in np.linspace(0, 1, 10):
        x = mcl_start[0] + t * (mcl_end[0] - mcl_start[0])
        y = mcl_start[1] + t * (mcl_end[1] - mcl_start[1])
        dot = Circle((x, y), 0.04, facecolor='magenta', edgecolor='darkmagenta', linewidth=1)
        ax2.add_patch(dot)
    
    # Draw LCL (Lateral Collateral Ligament) - right side - YELLOW
    lcl_start = (3.8, 3.0)
    lcl_end = (3.8, 1.5)
    lcl_line = FancyArrowPatch(
        lcl_start, lcl_end,
        arrowstyle='->',
        mutation_scale=20,
        color='gold',
        linewidth=3,
        alpha=0.8,
        label='LCL\n(Sparse Innervation)'
    )
    ax2.add_patch(lcl_line)
    
    # Add nociceptor dots along LCL (fewer - sparse innervation)
    for t in np.linspace(0, 1, 6):
        x = lcl_start[0] + t * (lcl_end[0] - lcl_start[0])
        y = lcl_start[1] + t * (lcl_end[1] - lcl_start[1])
        dot = Circle((x, y), 0.04, facecolor='gold', edgecolor='darkgoldenrod', linewidth=1)
        ax2.add_patch(dot)
    
    # Draw subchondral bone (tibial plateaus) - PURPLE
    # Medial plateau (left)
    medial_plateau2 = Ellipse(
        (1.5, 1.0), 0.5, 0.3,
        angle=0,
        facecolor='purple',
        edgecolor='darkviolet',
        linewidth=2,
        alpha=0.5
    )
    ax2.add_patch(medial_plateau2)
    
    # Lateral plateau (right)
    lateral_plateau2 = Ellipse(
        (3.5, 1.0), 0.5, 0.3,
        angle=0,
        facecolor='purple',
        edgecolor='darkviolet',
        linewidth=2,
        alpha=0.5
    )
    ax2.add_patch(lateral_plateau2)
    
    # Add nociceptor grid on plateaus
    for plateau_x in [1.5, 3.5]:
        for i in range(3):
            for j in range(2):
                x = plateau_x - 0.2 + i * 0.15
                y = 0.9 + j * 0.15
                dot = Circle((x, y), 0.03, facecolor='darkviolet', edgecolor='none', alpha=0.7)
                ax2.add_patch(dot)
    
    # Draw fat pad (Hoffa's) - behind patella - ORANGE
    fat_pad2 = Ellipse(
        (2.5, 2.2), 0.8, 0.6,
        angle=0,
        facecolor='orange',
        edgecolor='darkorange',
        linewidth=2,
        alpha=0.6
    )
    ax2.add_patch(fat_pad2)
    
    # Add nociceptor grid pattern in fat pad
    for i in range(5):
        for j in range(3):
            x = 2.1 + i * 0.15
            y = 2.0 + j * 0.15
            dot = Circle((x, y), 0.03, facecolor='darkorange', edgecolor='none', alpha=0.8)
            ax2.add_patch(dot)
    
    # ========================================================================
    # Add Legend and Information
    # ========================================================================
    
    # Create legend with structure information
    legend_elements = []
    colors = {
        'Joint Capsule': ('red', 'Dense'),
        "Hoffa's Fat Pad": ('orange', 'Very Dense'),
        'ACL': ('blue', 'Moderate'),
        'PCL': ('green', 'Moderate'),
        'MCL': ('magenta', 'Moderate'),
        'LCL': ('gold', 'Sparse'),
        'Subchondral Bone': ('purple', 'Moderate'),
        'Periosteum': ('cyan', 'Sparse'),
    }
    
    for name, (color, density) in colors.items():
        legend_elements.append(
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color,
                      markersize=10, label=f'{name} ({density})', markeredgecolor='black', markeredgewidth=1)
        )
    
    # Add legend to both subplots
    ax1.legend(handles=legend_elements[:4], loc='upper right', fontsize=9, framealpha=0.9)
    ax2.legend(handles=legend_elements[4:], loc='upper right', fontsize=9, framealpha=0.9)
    
    # Add information box
    info_text = (
        "Nociceptor Arrays:\n"
        "• Each structure contains a population of nociceptors\n"
        "• Nociceptors have varying thresholds and sensitivities\n"
        "• Activation depends on tissue stress/strain\n"
        "• Signals aggregate to form CNT (Computational Nociceptive Trace)"
    )
    
    fig.text(0.5, 0.02, info_text, ha='center', va='bottom', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Add structure details from config
    details_text = "Structure Details:\n"
    for key, config in KNEE_STRUCTURE_CONFIGS.items():
        if key in ['capsule', 'fat_pad', 'acl', 'pcl', 'mcl', 'lcl', 'subchondral_medial', 'periosteum_femur']:
            details_text += f"• {config.name}: {config.innervation_density} innervation, "
            details_text += f"grid {config.grid_shape}, weight {config.weight_in_cnt:.2f}\n"
    
    fig.text(0.5, 0.12, details_text, ha='center', va='bottom', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.15, 1, 0.98])
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"✓ Knee nociceptor visualization saved to: {output_path}")
    plt.close()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Visualize nociceptor locations in the knee"
    )
    parser.add_argument(
        "--output",
        default="plots/knee_nociceptor_locations.png",
        help="Output path for visualization",
    )
    parser.add_argument(
        "--title",
        default="Knee Nociceptor Array Locations",
        help="Plot title",
    )
    
    args = parser.parse_args()
    
    create_knee_diagram(Path(args.output), title=args.title)


if __name__ == "__main__":
    main()

