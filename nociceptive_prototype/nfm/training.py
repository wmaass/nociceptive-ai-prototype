"""
Training Loop for CNT Sequence Prediction

Self-supervised learning from rule-based CNT sequences.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from nociceptive_prototype.nfm.cnt_predictor import SimpleSSMPredictor, CNTPredictor


def generate_training_sequences(
    cnt_sequences: List[np.ndarray],
    biomechanical_sequences: Optional[List[np.ndarray]] = None,
    sequence_length: int = 50,
    prediction_horizon: int = 10,
) -> tuple:
    """
    Generate training sequences from CNT data.
    
    Args:
        cnt_sequences: List of CNT sequences
        biomechanical_sequences: Optional biomechanical feature sequences
        sequence_length: Length of input sequences
        prediction_horizon: How many steps ahead to predict
        
    Returns:
        Tuple of (input_sequences, target_sequences, biomech_inputs)
    """
    input_seqs = []
    target_seqs = []
    biomech_inputs = []
    
    for i, cnt_seq in enumerate(cnt_sequences):
        if len(cnt_seq) < sequence_length + prediction_horizon:
            continue
        
        # Create sliding windows
        for start in range(len(cnt_seq) - sequence_length - prediction_horizon + 1):
            input_seq = cnt_seq[start:start + sequence_length]
            target_seq = cnt_seq[start + sequence_length:start + sequence_length + prediction_horizon]
            
            input_seqs.append(input_seq)
            target_seqs.append(target_seq)
            
            # Add biomechanical features if available
            if biomechanical_sequences and i < len(biomechanical_sequences):
                biomech_seq = biomechanical_sequences[i]
                if len(biomech_seq) >= start + sequence_length:
                    biomech_inputs.append(biomech_seq[start:start + sequence_length])
                else:
                    biomech_inputs.append(None)
            else:
                biomech_inputs.append(None)
    
    return input_seqs, target_seqs, biomech_inputs


def train_predictor(
    predictor: SimpleSSMPredictor,
    cnt_sequences: List[np.ndarray],
    biomechanical_sequences: Optional[List[np.ndarray]] = None,
    epochs: int = 10,
    learning_rate: float = 0.01,
    verbose: bool = True,
):
    """
    Train CNT predictor on sequences.
    
    Args:
        predictor: SSM predictor to train
        cnt_sequences: List of CNT sequences
        biomechanical_sequences: Optional biomechanical feature sequences
        epochs: Number of training epochs
        learning_rate: Learning rate
        verbose: Print training progress
    """
    if verbose:
        print(f"Training CNT predictor...")
        print(f"  Sequences: {len(cnt_sequences)}")
        print(f"  Epochs: {epochs}")
    
    # Generate training data
    input_seqs, target_seqs, biomech_inputs = generate_training_sequences(
        cnt_sequences,
        biomechanical_sequences,
    )
    
    if len(input_seqs) == 0:
        if verbose:
            print("  ⚠ No training sequences generated")
        return
    
    if verbose:
        print(f"  Training samples: {len(input_seqs)}")
    
    # Train predictor
    predictor.train(
        input_seqs,
        biomech_inputs,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    
    if verbose:
        print(f"  ✓ Training complete")


def evaluate_predictor(
    predictor: SimpleSSMPredictor,
    cnt_sequences: List[np.ndarray],
    biomechanical_sequences: Optional[List[np.ndarray]] = None,
) -> dict:
    """
    Evaluate predictor performance.
    
    Args:
        predictor: Trained predictor
        cnt_sequences: Test sequences
        biomechanical_sequences: Optional biomechanical features
        
    Returns:
        Dictionary with evaluation metrics
    """
    input_seqs, target_seqs, biomech_inputs = generate_training_sequences(
        cnt_sequences,
        biomechanical_sequences,
    )
    
    if len(input_seqs) == 0:
        return {
            'n_samples': 0,
            'mse': None,
            'mae': None,
        }
    
    errors = []
    
    for input_seq, target_seq, biomech in zip(input_seqs, target_seqs, biomech_inputs):
        # Predict
        prediction = predictor.predict(
            input_seq,
            biomech,
            n_steps=len(target_seq),
        )
        
        # Compute error
        pred_cnts = prediction.future_cnts[:len(target_seq)]
        error = np.mean((pred_cnts - target_seq) ** 2)
        errors.append(error)
    
    errors = np.array(errors)
    
    return {
        'n_samples': len(input_seqs),
        'mse': np.mean(errors),
        'mae': np.mean(np.sqrt(errors)),
        'std_error': np.std(errors),
    }

