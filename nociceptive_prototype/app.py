from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional
import numpy as np

from dkt.providers import resolve_provider
from nociceptive_prototype.amm.memory import EpisodicMemory, NociceptivePrior
from nociceptive_prototype.dashboard.cli import DashboardCLI
from nociceptive_prototype.dkt.simulator import DigitalKneeTwin
from nociceptive_prototype.nfm.cnt_model import CNTEvent, CNTModel
from nociceptive_prototype.nfm.phase_model import PhaseDetector, PhaseState, PainPhase
from nociceptive_prototype.nfm.cnt_predictor import CNTPredictor, CNTPrediction


def main() -> None:
    args = _parse_args()
    data_dir = Path(args.data_dir)
    provider = None
    if args.provider:
        provider_kwargs = {}
        if args.provider == "opensim_febio":
            if args.opensim_runner:
                provider_kwargs["runner"] = args.opensim_runner
            if args.opensim_config:
                provider_kwargs["pipeline_config"] = args.opensim_config
        elif args.provider == "opensim_nociceptor":
            provider_kwargs["data_dir"] = args.opensim_data_dir
        provider = resolve_provider(args.provider, **provider_kwargs)
    twin = DigitalKneeTwin(seed=args.seed, provider=provider)
    memory = EpisodicMemory(data_dir=data_dir)
    cnt_model = CNTModel(memory=memory)
    
    # Initialize phase detector and predictor
    phase_detector = PhaseDetector()
    
    # Try to load trained model if available
    model_path = Path(args.model_path)
    if model_path.exists():
        try:
            cnt_predictor = CNTPredictor.load(str(model_path))
            print(f"✓ Loaded trained model from {model_path}")
        except Exception as e:
            print(f"⚠ Could not load model ({e}), using default predictor")
            cnt_predictor = CNTPredictor()
    else:
        cnt_predictor = CNTPredictor()
        print("ℹ Using untrained predictor (train with: python scripts/train_cnt_predictor.py)")
    
    dashboard = DashboardCLI()

    adaptive_logs: List[str] = []
    phase_states: List[PhaseState] = []
    predictions: List[CNTPrediction] = []
    
    for scenario in args.scenarios:
        simulation = twin.simulate(scenario=scenario, patient_id=args.patient_id)
        
        # Extract CNT sequence from simulation if available
        cnt_sequence = _extract_cnt_sequence(simulation)
        
        # Evaluate CNT event
        event = cnt_model.evaluate(simulation)
        memory.append(event)
        
        # Phase detection if we have a CNT sequence
        if cnt_sequence is not None and len(cnt_sequence['cnts']) > 1:
            phases = phase_detector.detect_phases(
                cnt_sequence['cnts'],
                cnt_sequence['times']
            )
            if phases:
                phase_states.extend(phases)
                # Get current phase
                current_phase = phases[-1]
                event.phase = current_phase.phase.name
                event.phase_confidence = current_phase.confidence
        
        # Sequence prediction if we have a CNT sequence
        if cnt_sequence is not None and len(cnt_sequence['cnts']) > 5:
            # Update predictor with CNT history
            for cnt_val in cnt_sequence['cnts']:
                cnt_predictor.update(cnt_val)
            
            # Predict future using the full CNT sequence as history
            # This gives better predictions than just using the predictor's internal history
            prediction = cnt_predictor.predictor.predict(
                cnt_sequence['cnts'],
                biomechanical_features=None,
                n_steps=100,  # Predict 1 second ahead (100 steps at 0.01s)
            )
            if prediction:
                predictions.append(prediction)
                event.predicted_cnt = float(prediction.future_cnts[-1]) if len(prediction.future_cnts) > 0 else None
                event.prediction_confidence = float(prediction.confidence[-1]) if len(prediction.confidence) > 0 else None
        
        priors = memory.consolidate(patient_id=args.patient_id)
        adaptive_logs.append(_adaptive_response(event, priors))
        
        # Enhanced dashboard with phases and predictions
        dashboard.render(
            memory.recent_events(patient_id=args.patient_id, limit=6),
            priors,
            phase_states=phase_states[-10:] if phase_states else None,
            predictions=predictions[-1] if predictions else None
        )

    print("\n=== Adaptive Behavior Suggestions ===")
    for log in adaptive_logs:
        print(log)
    
    # Show phase summary
    if phase_states:
        _print_phase_summary(phase_states)
    
    # Show prediction summary
    if predictions:
        _print_prediction_summary(predictions)


def _extract_cnt_sequence(simulation) -> Optional[dict]:
    """Extract CNT sequence from simulation context if available."""
    context = simulation.context
    if 'nociceptor_results' in context:
        nociceptor_results = context['nociceptor_results']
        if nociceptor_results:
            cnts = [r.get('cnt', 0.0) for r in nociceptor_results]
            times = [r.get('timestamp', i * 0.01) for i, r in enumerate(nociceptor_results)]
            return {'cnts': np.array(cnts), 'times': np.array(times)}
    
    # Fallback: extract from frames if available
    if simulation.frames:
        # Use stress as proxy for CNT if nociceptor results not available
        cnts = [frame.stress for frame in simulation.frames]
        times = [frame.time for frame in simulation.frames]
        return {'cnts': np.array(cnts), 'times': np.array(times)}
    
    return None


def _adaptive_response(event: CNTEvent, priors: List[NociceptivePrior]) -> str:
    bias = next((prior for prior in priors if prior.scenario == event.scenario), None)
    if event.cnt < 0.35:
        action = "Maintain cadence; no adjustment needed."
    elif event.cnt < 0.6:
        action = "Light medial load reduction (−8%) and increase stance time."
    else:
        action = "Strong avoidance: redistribute load (−20%) and drop knee flexion target."
    if bias and bias.mean_cnt > 0.55:
        action += " Prior memory suggests persistent nociceptive trend; schedule rehab consult."
    
    # Add phase-based recommendations
    if hasattr(event, 'phase'):
        phase = event.phase
        if phase == 'ALARM':
            action += " [ALARM: Immediate load reduction recommended]"
        elif phase == 'SENSITIZED':
            action += " [SENSITIZED: Consider rest period]"
        elif phase == 'IMPAIRMENT':
            action += " [IMPAIRMENT: Medical consultation advised]"
    
    # Add prediction-based early warning
    if hasattr(event, 'predicted_cnt') and event.predicted_cnt is not None:
        if event.predicted_cnt > event.cnt * 1.2:
            action += f" [WARNING: CNT predicted to rise to {event.predicted_cnt:.2f}]"
    
    patient_label = event.patient_id or "global"
    return f"{patient_label}:{event.scenario:>12} CNT {event.cnt:.2f} → {action}"


def _print_phase_summary(phase_states: List[PhaseState]) -> None:
    """Print summary of detected phases."""
    print("\n=== Phase Detection Summary ===")
    if not phase_states:
        print("No phases detected.")
        return
    
    # Count phases
    phase_counts = {}
    for state in phase_states:
        phase_name = state.phase.name
        phase_counts[phase_name] = phase_counts.get(phase_name, 0) + 1
    
    print("Phase Distribution:")
    for phase_name, count in sorted(phase_counts.items()):
        percentage = (count / len(phase_states)) * 100
        print(f"  {phase_name:>12}: {count:>4} ({percentage:>5.1f}%)")
    
    # Show transitions
    transitions = []
    for i in range(1, len(phase_states)):
        if phase_states[i].phase != phase_states[i-1].phase:
            transitions.append((
                phase_states[i-1].phase.name,
                phase_states[i].phase.name,
                phase_states[i].time
            ))
    
    if transitions:
        print(f"\nPhase Transitions: {len(transitions)}")
        for from_phase, to_phase, time in transitions[:5]:  # Show first 5
            print(f"  {from_phase} → {to_phase} at t={time:.2f}s")
        if len(transitions) > 5:
            print(f"  ... and {len(transitions) - 5} more")


def _print_prediction_summary(predictions: List[CNTPrediction]) -> None:
    """Print summary of CNT predictions."""
    print("\n=== CNT Prediction Summary ===")
    if not predictions:
        print("No predictions available.")
        return
    
    latest = predictions[-1]
    print(f"Latest Prediction:")
    print(f"  Horizon: {latest.horizon:.2f} s")
    print(f"  Steps: {len(latest.future_cnts)}")
    if len(latest.future_cnts) > 0:
        print(f"  Predicted CNT range: {latest.future_cnts.min():.3f} - {latest.future_cnts.max():.3f}")
        print(f"  Mean confidence: {latest.confidence.mean():.3f}")
        print(f"  Final predicted CNT: {latest.future_cnts[-1]:.3f} (confidence: {latest.confidence[-1]:.3f})")


def _parse_args():
    parser = argparse.ArgumentParser(description="Run the Nociceptive AI prototype loop.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["normal", "acl_deficient", "meniscus_overload"],
        help="Scenario names to simulate (default: normal acl_deficient meniscus_overload)",
    )
    parser.add_argument(
        "--data-dir",
        default="nociceptive_prototype/data",
        help="Directory used for episodic memory artifacts.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic runs.")
    parser.add_argument(
        "--provider",
        choices=["synthetic", "opensim_febio", "opensim_nociceptor"],
        default="synthetic",
        help="Simulation provider backend for the DKT.",
    )
    parser.add_argument(
        "--opensim-runner",
        help="Path to OpenSim/FEBio runner script (when provider=opensim_febio).",
    )
    parser.add_argument(
        "--opensim-config",
        "--config",
        dest="opensim_config",
        help="Pipeline config JSON (when provider=opensim_febio).",
    )
    parser.add_argument(
        "--opensim-data-dir",
        default="data",
        help="Data directory for OpenSim models and motion files (when provider=opensim_nociceptor).",
    )
    parser.add_argument(
        "--patient-id",
        default="PAT-001",
        help="Patient identifier to simulate (default: PAT-001).",
    )
    parser.add_argument(
        "--model-path",
        default="models/cnt_predictor.npz",
        help="Path to trained CNT predictor model (default: models/cnt_predictor.npz).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
