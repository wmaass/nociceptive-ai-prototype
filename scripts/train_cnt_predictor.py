#!/usr/bin/env python
"""
Train CNT Predictor on Rule-Based CNT Sequences

Generates training data from OpenSim simulations and trains the SSM predictor.

Usage:
    conda activate opensim-env
    PYTHONPATH=. python scripts/train_cnt_predictor.py \
        --scenarios normal acl_deficient meniscus_overload \
        --epochs 50 \
        --output models/cnt_predictor.npz
"""

import argparse
import sys
from pathlib import Path
import numpy as np

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dkt.providers import resolve_provider
from dkt.config import SCENARIOS
from nociceptive_prototype.nfm.cnt_predictor import CNTPredictor
from nociceptive_prototype.nfm.training import train_predictor, evaluate_predictor


def generate_training_data(
    provider,
    scenarios: list[str],
    n_sequences_per_scenario: int = 10,
    steps: int = 101,
    duration_s: float = 1.0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Generate CNT sequences from OpenSim simulations.
    
    Returns:
        Tuple of (cnt_sequences, biomechanical_sequences)
    """
    cnt_sequences = []
    biomechanical_sequences = []
    
    print(f"Generating training data from {len(scenarios)} scenarios...")
    
    for scenario_name in scenarios:
        if scenario_name not in SCENARIOS:
            print(f"  ⚠ Unknown scenario: {scenario_name}")
            continue
        
        config = SCENARIOS[scenario_name]
        print(f"  Scenario: {scenario_name}")
        
        for i in range(n_sequences_per_scenario):
            # Generate simulation
            output = provider.generate(
                config,
                steps=steps,
                duration_s=duration_s,
                seed=42 + i,
            )
            
            # Extract CNT sequence from context
            if 'nociceptor_results' in output.context:
                nociceptor_results = output.context['nociceptor_results']
                cnts = [r.get('cnt', 0.0) for r in nociceptor_results]
                if len(cnts) > 0:
                    cnt_sequences.append(np.array(cnts))
                    
                    # Extract biomechanical features if available
                    biomech_features = []
                    for r in nociceptor_results:
                        # Use structure activations as features
                        structures = r.get('structures', {})
                        features = [
                            structures.get('capsule', {}).get('mean', 0.0),
                            structures.get('fat_pad', {}).get('mean', 0.0),
                            structures.get('acl', {}).get('mean', 0.0),
                            structures.get('mcl', {}).get('mean', 0.0),
                        ]
                        biomech_features.append(features)
                    
                    if len(biomech_features) > 0:
                        biomechanical_sequences.append(np.array(biomech_features))
                    else:
                        biomechanical_sequences.append(None)
            else:
                # Fallback: use stress as proxy
                if output.frames:
                    cnts = [frame.stress for frame in output.frames]
                    cnt_sequences.append(np.array(cnts))
                    biomechanical_sequences.append(None)
    
    print(f"  ✓ Generated {len(cnt_sequences)} CNT sequences")
    return cnt_sequences, biomechanical_sequences


def main():
    parser = argparse.ArgumentParser(
        description="Train CNT predictor on rule-based CNT sequences"
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["normal", "acl_deficient", "meniscus_overload"],
        help="Scenarios to use for training",
    )
    parser.add_argument(
        "--provider",
        default="opensim_nociceptor",
        choices=["opensim_nociceptor", "synthetic"],
        help="Provider to use",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Data directory for OpenSim",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="Learning rate",
    )
    parser.add_argument(
        "--n-sequences",
        type=int,
        default=10,
        help="Number of sequences per scenario",
    )
    parser.add_argument(
        "--output",
        default="models/cnt_predictor.npz",
        help="Output path for trained model",
    )
    parser.add_argument(
        "--test-split",
        type=float,
        default=0.2,
        help="Fraction of data to use for testing",
    )
    
    args = parser.parse_args()
    
    # Initialize provider
    provider_kwargs = {}
    if args.provider == "opensim_nociceptor":
        provider_kwargs["data_dir"] = args.data_dir
    
    provider = resolve_provider(args.provider, **provider_kwargs)
    
    # Generate training data
    cnt_sequences, biomechanical_sequences = generate_training_data(
        provider,
        args.scenarios,
        n_sequences_per_scenario=args.n_sequences,
    )
    
    if len(cnt_sequences) == 0:
        print("✗ No training data generated")
        return
    
    # Split into train/test
    n_test = int(len(cnt_sequences) * args.test_split)
    train_cnt = cnt_sequences[:-n_test] if n_test > 0 else cnt_sequences
    test_cnt = cnt_sequences[-n_test:] if n_test > 0 else []
    train_biomech = biomechanical_sequences[:-n_test] if n_test > 0 else biomechanical_sequences
    test_biomech = biomechanical_sequences[-n_test:] if n_test > 0 else []
    
    print(f"\nTraining split: {len(train_cnt)} train, {len(test_cnt)} test")
    
    # Initialize predictor
    predictor = CNTPredictor(use_real_ssm=True)
    
    # Train
    print("\n" + "="*70)
    print("Training CNT Predictor")
    print("="*70)
    
    train_predictor(
        predictor.predictor,
        train_cnt,
        train_biomech,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )
    
    # Evaluate
    if len(test_cnt) > 0:
        print("\n" + "="*70)
        print("Evaluating on Test Set")
        print("="*70)
        
        metrics = evaluate_predictor(
            predictor.predictor,
            test_cnt,
            test_biomech,
        )
        
        print(f"  Test samples: {metrics['n_samples']}")
        if metrics['mse'] is not None:
            print(f"  MSE: {metrics['mse']:.6f}")
            print(f"  MAE: {metrics['mae']:.6f}")
            print(f"  Std error: {metrics['std_error']:.6f}")
    
    # Save model
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save predictor state
    np.savez(
        str(output_path),
        A=predictor.predictor.A,
        B=predictor.predictor.B,
        C=predictor.predictor.C,
        D=predictor.predictor.D,
        Q=predictor.predictor.Q,
        R=predictor.predictor.R,
        P0=predictor.predictor.P0,
        state_dim=predictor.predictor.state_dim,
        hidden_dim=predictor.predictor.hidden_dim,
        prediction_horizon=predictor.predictor.prediction_horizon,
        dt=predictor.predictor.dt,
        is_trained=predictor.predictor.is_trained,
        training_loss_history=np.array(predictor.predictor.training_loss_history),
    )
    
    print(f"\n✓ Model saved to: {output_path}")
    print(f"  Use this model with CNTPredictor.load()")


if __name__ == "__main__":
    main()

