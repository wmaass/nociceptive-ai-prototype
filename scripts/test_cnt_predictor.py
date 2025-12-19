#!/usr/bin/env python
"""
Test CNT Sequence Predictor

Tests the SSM-based CNT prediction model.

Usage:
    PYTHONPATH=. python scripts/test_cnt_predictor.py
"""

import sys
from pathlib import Path
import numpy as np

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from nociceptive_prototype.nfm.cnt_predictor import CNTPredictor, SimpleSSMPredictor
from nociceptive_prototype.nfm.training import train_predictor, evaluate_predictor


def generate_training_sequences(n_sequences: int = 10) -> list:
    """Generate synthetic CNT sequences for training."""
    sequences = []
    
    for i in range(n_sequences):
        # Generate varied CNT patterns
        length = 100 + np.random.randint(0, 50)
        times = np.linspace(0, 1.0, length)
        
        # Different patterns
        if i % 3 == 0:
            # Normal gait pattern
            cnts = 0.15 + 0.05 * np.sin(2 * np.pi * times * 2)
        elif i % 3 == 1:
            # Elevated pattern
            cnts = 0.4 + 0.1 * np.sin(2 * np.pi * times)
        else:
            # Spike pattern
            cnts = 0.2 + 0.05 * np.sin(2 * np.pi * times)
            spike_idx = np.random.randint(20, 80)
            cnts[spike_idx:spike_idx+10] += 0.3
        
        cnts = np.clip(cnts, 0.0, 1.0)
        sequences.append(cnts)
    
    return sequences


def test_predictor():
    """Test CNT predictor."""
    print("="*70)
    print("CNT Sequence Predictor Test")
    print("="*70)
    
    # Generate training data
    print("\nGenerating training sequences...")
    training_sequences = generate_training_sequences(20)
    test_sequences = generate_training_sequences(5)
    
    print(f"  Training sequences: {len(training_sequences)}")
    print(f"  Test sequences: {len(test_sequences)}")
    
    # Create predictor
    predictor = SimpleSSMPredictor(
        state_dim=8,
        hidden_dim=16,
        prediction_horizon=0.5,  # 0.5 seconds ahead
        dt=0.01,
    )
    
    # Train
    print("\nTraining predictor...")
    train_predictor(
        predictor,
        training_sequences,
        epochs=10,
        verbose=True,
    )
    
    # Test prediction
    print("\n" + "="*70)
    print("Prediction Test")
    print("="*70)
    
    test_seq = test_sequences[0]
    history_length = 20
    
    # Create predictor with history
    cnt_predictor = CNTPredictor(predictor, history_length=history_length)
    
    # Update with history
    for cnt in test_seq[:history_length]:
        cnt_predictor.update(cnt)
    
    # Predict future
    prediction = cnt_predictor.predict_future(n_steps=50)
    
    print(f"\nPrediction Results:")
    print(f"  Horizon: {prediction.horizon:.2f} s")
    print(f"  Steps: {len(prediction.future_cnts)}")
    print(f"  Mean predicted CNT: {prediction.future_cnts.mean():.3f}")
    print(f"  Mean confidence: {prediction.confidence.mean():.3f}")
    
    # Compare to actual future
    actual_future = test_seq[history_length:history_length+50]
    if len(actual_future) == len(prediction.future_cnts):
        error = np.mean((prediction.future_cnts - actual_future) ** 2)
        print(f"  Prediction error (MSE): {error:.4f}")
    
    # Evaluate on test set
    print("\n" + "="*70)
    print("Evaluation on Test Set")
    print("="*70)
    
    metrics = evaluate_predictor(predictor, test_sequences)
    print(f"  Test samples: {metrics['n_samples']}")
    if metrics['mse'] is not None:
        print(f"  MSE: {metrics['mse']:.4f}")
        print(f"  MAE: {metrics['mae']:.4f}")
        print(f"  Std error: {metrics['std_error']:.4f}")
    
    print("\n✓ CNT predictor test complete!")


def main():
    test_predictor()


if __name__ == "__main__":
    main()

