"""
Dashboard Visualizations for Phases and Predictions

Provides plotting capabilities for CNT phases, predictions, and trajectories.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
from pathlib import Path

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from nociceptive_prototype.nfm.phase_model import PhaseState, PainPhase
from nociceptive_prototype.nfm.cnt_predictor import CNTPrediction


class DashboardVisualizer:
    """Creates visualizations for the dashboard."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save plots (None = don't save)
        """
        self.output_dir = output_dir
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    def plot_phase_timeline(
        self,
        phase_states: List[PhaseState],
        cnt_values: Optional[np.ndarray] = None,
        times: Optional[np.ndarray] = None,
        save_path: Optional[Path] = None,
    ) -> Optional[Path]:
        """
        Plot CNT timeline with phase coloring.
        
        Args:
            phase_states: List of phase states
            cnt_values: CNT values (if not provided, extracted from phase_states)
            times: Time points (if not provided, extracted from phase_states)
            save_path: Path to save plot (optional)
            
        Returns:
            Path to saved plot if saved, None otherwise
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if not phase_states:
            return None
        
        # Extract data
        if cnt_values is None:
            cnt_values = np.array([s.cnt for s in phase_states])
        if times is None:
            times = np.array([s.time for s in phase_states])
        
        # Phase colors
        phase_colors = {
            PainPhase.SAFE: 'green',
            PainPhase.ALARM: 'red',
            PainPhase.ADAPTATION: 'orange',
            PainPhase.SENSITIZED: 'purple',
            PainPhase.IMPAIRMENT: 'darkred',
        }
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot CNT with phase coloring
        for i in range(len(phase_states) - 1):
            phase = phase_states[i].phase
            color = phase_colors.get(phase, 'gray')
            ax.plot(
                times[i:i+2],
                cnt_values[i:i+2],
                color=color,
                linewidth=2,
                alpha=0.7,
            )
        
        # Add phase regions
        current_phase = None
        phase_start = None
        for i, state in enumerate(phase_states):
            if state.phase != current_phase:
                if current_phase is not None and phase_start is not None:
                    # Fill region
                    color = phase_colors.get(current_phase, 'gray')
                    ax.axvspan(
                        phase_states[phase_start].time,
                        state.time,
                        alpha=0.2,
                        color=color,
                        label=current_phase.name if phase_start == 0 or phase_states[phase_start-1].phase != current_phase else '',
                    )
                current_phase = state.phase
                phase_start = i
        
        # Final region
        if current_phase is not None and phase_start is not None:
            color = phase_colors.get(current_phase, 'gray')
            ax.axvspan(
                phase_states[phase_start].time,
                phase_states[-1].time,
                alpha=0.2,
                color=color,
                label=current_phase.name if phase_start == 0 or phase_states[phase_start-1].phase != current_phase else '',
            )
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('CNT')
        ax.set_title('CNT Timeline with Phase Detection')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        
        # Save or return
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return save_path
        elif self.output_dir:
            save_path = self.output_dir / 'phase_timeline.png'
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return save_path
        else:
            return None
    
    def plot_prediction_trajectory(
        self,
        cnt_history: np.ndarray,
        prediction: CNTPrediction,
        history_times: Optional[np.ndarray] = None,
        save_path: Optional[Path] = None,
    ) -> Optional[Path]:
        """
        Plot CNT history with predicted trajectory.
        
        Args:
            cnt_history: Historical CNT values
            prediction: CNT prediction
            history_times: Time points for history (if None, uses indices)
            save_path: Path to save plot (optional)
            
        Returns:
            Path to saved plot if saved, None otherwise
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        # Prepare times
        if history_times is None:
            history_times = np.arange(len(cnt_history)) * 0.01
        
        # Future times start from end of history
        future_times = history_times[-1] + prediction.future_times
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot history
        ax.plot(
            history_times,
            cnt_history,
            'b-',
            linewidth=2,
            label='Observed CNT',
        )
        
        # Plot prediction
        ax.plot(
            future_times,
            prediction.future_cnts,
            'r--',
            linewidth=2,
            label='Predicted CNT',
            alpha=0.7,
        )
        
        # Add confidence bands
        upper_bound = prediction.future_cnts + (1.0 - prediction.confidence) * 0.5
        lower_bound = prediction.future_cnts - (1.0 - prediction.confidence) * 0.5
        ax.fill_between(
            future_times,
            lower_bound,
            upper_bound,
            alpha=0.2,
            color='red',
            label='Confidence band',
        )
        
        # Vertical line at prediction start
        ax.axvline(
            history_times[-1],
            color='gray',
            linestyle=':',
            linewidth=1,
            label='Now',
        )
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('CNT')
        ax.set_title('CNT Prediction Trajectory')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        
        # Save or return
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return save_path
        elif self.output_dir:
            save_path = self.output_dir / 'prediction_trajectory.png'
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return save_path
        else:
            return None
    
    def plot_phase_distribution(
        self,
        phase_states: List[PhaseState],
        save_path: Optional[Path] = None,
    ) -> Optional[Path]:
        """
        Plot phase distribution pie chart.
        
        Args:
            phase_states: List of phase states
            save_path: Path to save plot (optional)
            
        Returns:
            Path to saved plot if saved, None otherwise
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if not phase_states:
            return None
        
        # Count phases
        phase_counts = {}
        for state in phase_states:
            phase_name = state.phase.name
            phase_counts[phase_name] = phase_counts.get(phase_name, 0) + 1
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 8))
        
        labels = list(phase_counts.keys())
        sizes = list(phase_counts.values())
        colors = {
            'SAFE': 'green',
            'ALARM': 'red',
            'ADAPTATION': 'orange',
            'SENSITIZED': 'purple',
            'IMPAIRMENT': 'darkred',
        }
        plot_colors = [colors.get(label, 'gray') for label in labels]
        
        ax.pie(
            sizes,
            labels=labels,
            colors=plot_colors,
            autopct='%1.1f%%',
            startangle=90,
        )
        ax.set_title('Phase Distribution')
        
        # Save or return
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return save_path
        elif self.output_dir:
            save_path = self.output_dir / 'phase_distribution.png'
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return save_path
        else:
            return None

