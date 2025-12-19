from __future__ import annotations

from typing import Dict, Iterable, List, Optional
import numpy as np
from pathlib import Path

from nociceptive_prototype.amm.memory import NociceptivePrior

# Try to import visualizations
try:
    from nociceptive_prototype.dashboard.visualizations import DashboardVisualizer
    VISUALIZATIONS_AVAILABLE = True
except ImportError:
    VISUALIZATIONS_AVAILABLE = False


class DashboardCLI:
    """Minimal textual dashboard for CNT timelines and priors."""
    
    def __init__(self, enable_plots: bool = True, plot_output_dir: Optional[Path] = None):
        """
        Initialize dashboard.
        
        Args:
            enable_plots: Enable plot generation (if matplotlib available)
            plot_output_dir: Directory to save plots (default: plots/)
        """
        self.enable_plots = enable_plots and VISUALIZATIONS_AVAILABLE
        self.plot_output_dir = plot_output_dir or Path("plots")
        if self.enable_plots:
            self.visualizer = DashboardVisualizer(output_dir=self.plot_output_dir)
        else:
            self.visualizer = None

    def render(
        self,
        events: Iterable[Dict],
        priors: List[NociceptivePrior],
        phase_states: Optional[List] = None,
        predictions: Optional[object] = None,
    ) -> str:
        events_list = list(events)
        lines = ["\n=== CNT Timeline (last runs) ==="]
        lines.extend(self._timeline(events_list))
        lines.append("\n=== Nociceptive Priors ===")
        lines.extend(self._prior_table(priors))
        
        # Add phase information
        if phase_states:
            lines.append("\n=== Phase Detection ===")
            lines.extend(self._phase_summary(phase_states))
        
        # Add prediction information
        if predictions:
            lines.append("\n=== CNT Prediction ===")
            lines.extend(self._prediction_summary(predictions))
        
        snapshot = "\n".join(lines)
        print(snapshot)
        
        # Generate plots if available
        if self.enable_plots and self.visualizer:
            self._generate_plots(phase_states, predictions, events_list)
        
        return snapshot
    
    def _generate_plots(
        self,
        phase_states: Optional[List],
        predictions: Optional[object],
        events: List[Dict],
    ):
        """Generate visualization plots."""
        if phase_states:
            try:
                # Extract CNT and times from phase states
                cnt_values = np.array([s.cnt for s in phase_states])
                times = np.array([s.time for s in phase_states])
                
                # Plot phase timeline
                plot_path = self.visualizer.plot_phase_timeline(
                    phase_states,
                    cnt_values,
                    times,
                )
                if plot_path:
                    print(f"\n  📊 Phase timeline plot: {plot_path}")
                
                # Plot phase distribution
                plot_path = self.visualizer.plot_phase_distribution(phase_states)
                if plot_path:
                    print(f"  📊 Phase distribution plot: {plot_path}")
            except Exception as e:
                print(f"  ⚠ Could not generate phase plots: {e}")
        
        if predictions:
            try:
                # Extract CNT history from events
                if events:
                    cnt_history = np.array([e.get('cnt', 0.0) for e in events])
                    if len(cnt_history) > 0:
                        plot_path = self.visualizer.plot_prediction_trajectory(
                            cnt_history,
                            predictions,
                        )
                        if plot_path:
                            print(f"  📊 Prediction trajectory plot: {plot_path}")
            except Exception as e:
                print(f"  ⚠ Could not generate prediction plot: {e}")

    def _timeline(self, events: List[Dict]) -> List[str]:
        if not events:
            return ["No CNT events recorded yet."]
        timeline = []
        for event in events:
            bar = self._cnt_bar(event["cnt"])
            patient_label = event.get("patient_id") or "global"
            timeline.append(f"{patient_label}:{event['scenario']:>12} CNT {event['cnt']:.2f} {bar}")
        return timeline

    def _prior_table(self, priors: List[NociceptivePrior]) -> List[str]:
        if not priors:
            return ["No priors consolidated."]
        header = "Scenario            | mean CNT | peak CNT | episodes"
        rows = [header, "-" * len(header)]
        for prior in priors:
            rows.append(
                f"{prior.scenario:>18} |    {prior.mean_cnt:.2f} |     {prior.peak_cnt:.2f} |    {prior.episodes}"
            )
        return rows

    def _cnt_bar(self, cnt: float, width: int = 20) -> str:
        filled = int(cnt * width)
        return "[" + "#" * filled + "-" * (width - filled) + "]"
    
    def _phase_summary(self, phase_states: List) -> List[str]:
        """Generate phase summary text."""
        if not phase_states:
            return ["No phase data available."]
        
        lines = []
        current_phase = phase_states[-1]
        lines.append(f"Current Phase: {current_phase.phase.name} (confidence: {current_phase.confidence:.2f})")
        lines.append(f"  CNT: {current_phase.cnt:.3f}, Velocity: {current_phase.cnt_velocity:.3f}/s")
        
        # Count phases
        phase_counts = {}
        for state in phase_states:
            phase_name = state.phase.name
            phase_counts[phase_name] = phase_counts.get(phase_name, 0) + 1
        
        lines.append("Phase Distribution:")
        for phase_name, count in sorted(phase_counts.items()):
            percentage = (count / len(phase_states)) * 100
            lines.append(f"  {phase_name:>12}: {count:>4} ({percentage:>5.1f}%)")
        
        return lines
    
    def _prediction_summary(self, prediction) -> List[str]:
        """Generate prediction summary text."""
        lines = []
        lines.append(f"Horizon: {prediction.horizon:.2f} s, Steps: {len(prediction.future_cnts)}")
        
        if len(prediction.future_cnts) > 0:
            lines.append(f"Predicted CNT: {prediction.future_cnts[-1]:.3f}")
            lines.append(f"Confidence: {prediction.confidence[-1]:.3f}")
            lines.append(f"Range: {prediction.future_cnts.min():.3f} - {prediction.future_cnts.max():.3f}")
            
            # Show trajectory preview
            if len(prediction.future_cnts) > 0:
                preview_steps = min(10, len(prediction.future_cnts))
                preview_cnts = prediction.future_cnts[:preview_steps]
                preview_str = " ".join([f"{c:.2f}" for c in preview_cnts])
                lines.append(f"Trajectory (first {preview_steps} steps): {preview_str}")
        
        return lines
