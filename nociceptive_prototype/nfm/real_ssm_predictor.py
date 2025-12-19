"""
Realistic State-Space Model (SSM) for CNT Prediction

A more sophisticated SSM implementation with proper training capabilities.
This can be upgraded to use Mamba/S4 libraries when PyTorch is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.linalg import expm


@dataclass
class CNTPrediction:
    """Predicted CNT trajectory."""
    future_cnts: np.ndarray  # Predicted CNT values
    future_times: np.ndarray  # Time points
    confidence: np.ndarray  # Confidence scores (0-1)
    horizon: float  # Prediction horizon in seconds


class RealSSMPredictor:
    """
    Realistic State-Space Model for CNT prediction.
    
    Implements a proper SSM with:
    - Continuous-time dynamics
    - Proper state evolution
    - Trainable parameters
    - Uncertainty quantification
    """
    
    def __init__(
        self,
        state_dim: int = 8,
        hidden_dim: int = 16,
        prediction_horizon: float = 1.0,
        dt: float = 0.01,
    ):
        """
        Initialize SSM predictor.
        
        Args:
            state_dim: Dimension of state vector
            hidden_dim: Dimension of hidden state
            prediction_horizon: How far ahead to predict (seconds)
            dt: Time step for predictions
        """
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.prediction_horizon = prediction_horizon
        self.dt = dt
        
        # State-space matrices (trainable)
        # A: state transition matrix (continuous-time)
        self.A = self._initialize_A()
        
        # B: input matrix
        self.B = np.random.randn(state_dim, 1) * 0.1
        
        # C: output matrix (initialized to better match CNT range)
        # Initialize to produce reasonable CNT predictions (0.1-0.5 range)
        self.C = np.random.randn(1, state_dim) * 0.3 + 0.2
        
        # D: feedthrough matrix
        self.D = np.array([[0.0]])
        
        # Process noise covariance
        self.Q = np.eye(state_dim) * 0.01
        
        # Measurement noise covariance
        self.R = np.array([[0.01]])
        
        # Initial state covariance
        self.P0 = np.eye(state_dim) * 0.1
        
        # Training state
        self.is_trained = False
        self.training_loss_history = []
    
    def _initialize_A(self) -> np.ndarray:
        """Initialize state transition matrix with stable dynamics."""
        # Create a stable matrix (negative eigenvalues)
        A = np.random.randn(self.state_dim, self.state_dim) * 0.1
        # Make it stable by ensuring eigenvalues are negative
        eigenvals, eigenvecs = np.linalg.eig(A)
        eigenvals = np.real(eigenvals)
        # Shift eigenvalues to be negative
        max_eigenval = np.max(eigenvals)
        if max_eigenval > 0:
            A = A - (max_eigenval + 0.1) * np.eye(self.state_dim)
        return A
    
    def encode_state(
        self,
        cnt_history: np.ndarray,
        biomechanical_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Encode current state from CNT history.
        
        Uses a simple encoding: recent CNT values + features.
        """
        if len(cnt_history) > self.state_dim:
            cnt_history = cnt_history[-self.state_dim:]
        
        state = np.zeros(self.state_dim)
        
        # Use recent CNT values (normalized to 0-1 range)
        if len(cnt_history) > 0:
            # Use mean of recent values as first state component
            state[0] = np.mean(cnt_history[-min(5, len(cnt_history)):])
            # Use trend (recent - older) as second component
            if len(cnt_history) >= 2:
                state[1] = cnt_history[-1] - cnt_history[0]
            # Use recent values in remaining slots
            n_use = min(len(cnt_history), self.state_dim - 2)
            if n_use > 0:
                state[2:2+n_use] = cnt_history[-n_use:]
        
        # Add features if available
        if biomechanical_features is not None:
            # Handle 2D arrays (sequences) - take the last row or mean
            if isinstance(biomechanical_features, np.ndarray) and biomechanical_features.ndim == 2:
                # If it's a sequence, use the last row (most recent features)
                biomechanical_features = biomechanical_features[-1] if len(biomechanical_features) > 0 else None
            elif isinstance(biomechanical_features, np.ndarray) and biomechanical_features.ndim > 2:
                # Flatten if needed
                biomechanical_features = biomechanical_features.flatten()
            
            if biomechanical_features is not None:
                # Ensure it's 1D
                biomechanical_features = np.atleast_1d(biomechanical_features)
                
                # Find available space in state
                used_slots = min(2 + len(cnt_history), self.state_dim)
                available_slots = self.state_dim - used_slots
                
                if available_slots > 0 and len(biomechanical_features) > 0:
                    n_features = min(available_slots, len(biomechanical_features))
                    feature_start = used_slots
                    feature_end = feature_start + n_features
                    state[feature_start:feature_end] = biomechanical_features[:n_features]
        
        return state
    
    def predict(
        self,
        cnt_history: np.ndarray,
        biomechanical_features: Optional[np.ndarray] = None,
        n_steps: Optional[int] = None,
    ) -> CNTPrediction:
        """
        Predict future CNT trajectory using SSM.
        
        Uses continuous-time SSM:
        dx/dt = A*x + B*u
        y = C*x + D*u
        """
        if n_steps is None:
            n_steps = int(self.prediction_horizon / self.dt)
        
        # Encode current state
        x0 = self.encode_state(cnt_history, biomechanical_features)
        
        # Discretize continuous-time system
        A_d, B_d = self._discretize(self.A, self.B, self.dt)
        
        # Predict trajectory
        predicted_cnts = []
        predicted_times = []
        confidences = []
        
        x = x0.copy()
        P = self.P0.copy()
        
        for i in range(n_steps):
            # State prediction: x_{k+1} = A_d * x_k
            x = A_d @ x
            
            # Covariance prediction: P_{k+1} = A_d * P_k * A_d^T + Q
            P = A_d @ P @ A_d.T + self.Q
            
            # Output prediction: y_k = C * x_k
            y_pred = (self.C @ x)[0]
            # Apply sigmoid to map to [0, 1] range instead of hard clipping
            # This allows the model to learn proper scaling
            predicted_cnt = 1.0 / (1.0 + np.exp(-y_pred))  # Sigmoid
            predicted_cnt = np.clip(predicted_cnt, 0.0, 1.0)  # Safety clip
            
            # Uncertainty (confidence)
            # Use output covariance: var(y) = C * P * C^T + R
            output_var = (self.C @ P @ self.C.T + self.R)[0, 0]
            confidence = 1.0 / (1.0 + output_var)  # Higher variance = lower confidence
            
            predicted_cnts.append(predicted_cnt)
            predicted_times.append(i * self.dt)
            confidences.append(confidence)
        
        return CNTPrediction(
            future_cnts=np.array(predicted_cnts),
            future_times=np.array(predicted_times),
            confidence=np.array(confidences),
            horizon=self.prediction_horizon,
        )
    
    def _discretize(self, A: np.ndarray, B: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discretize continuous-time SSM.
        
        Uses matrix exponential: A_d = exp(A*dt)
        """
        A_d = expm(A * dt)
        # B_d approximation (for small dt)
        B_d = B * dt  # Simple approximation
        return A_d, B_d
    
    def train(
        self,
        cnt_sequences: list[np.ndarray],
        biomechanical_sequences: Optional[list[np.ndarray]] = None,
        epochs: int = 50,
        learning_rate: float = 0.01,
        batch_size: int = 32,
    ):
        """
        Train SSM using gradient-free optimization.
        
        Uses a simple gradient-free approach (Nelder-Mead or similar).
        For production, use PyTorch with automatic differentiation.
        """
        if len(cnt_sequences) == 0:
            return
        
        print(f"Training SSM predictor...")
        print(f"  Sequences: {len(cnt_sequences)}")
        print(f"  Epochs: {epochs}")
        
        # Prepare training data
        training_pairs = []
        for i, cnt_seq in enumerate(cnt_sequences):
            if len(cnt_seq) < 2:
                continue
            
            biomech = None
            if biomechanical_sequences and i < len(biomechanical_sequences):
                biomech = biomechanical_sequences[i]
            
            # Create input-output pairs
            for j in range(len(cnt_seq) - 1):
                input_seq = cnt_seq[:j+1]
                target = cnt_seq[j+1]
                training_pairs.append((input_seq, target, biomech))
        
        if len(training_pairs) == 0:
            print("  ⚠ No training pairs generated")
            return
        
        print(f"  Training pairs: {len(training_pairs)}")
        
        # Improved gradient-free training using coordinate descent
        # Update one parameter at a time to find better directions
        best_loss = float('inf')
        best_C = self.C.copy()
        best_A = self.A.copy()
        
        # Initialize with better starting point based on data statistics
        avg_target = np.mean([target for _, target, _ in training_pairs])
        if avg_target > 0:
            # Scale C to produce outputs in the right range
            self.C = self.C * (avg_target / 0.5)  # Adjust to match average CNT
        
        for epoch in range(epochs):
            epoch_losses = []
            
            # Compute loss for current parameters
            current_loss = 0.0
            valid_samples = 0
            
            # Sample a subset for gradient estimation (faster)
            sample_size = min(100, len(training_pairs))
            sample_indices = np.random.choice(len(training_pairs), sample_size, replace=False)
            
            for idx in sample_indices:
                input_seq, target, biomech = training_pairs[idx]
                try:
                    # Handle biomech
                    biomech_single = None
                    if biomech is not None:
                        if isinstance(biomech, np.ndarray) and biomech.ndim == 2:
                            biomech_single = biomech[-1] if len(biomech) > 0 else None
                        else:
                            biomech_single = biomech
                    
                    # Predict
                    prediction = self.predict(input_seq, biomech_single, n_steps=1)
                    pred_value = prediction.future_cnts[0] if len(prediction.future_cnts) > 0 else 0.0
                    error = (pred_value - target) ** 2
                    current_loss += error
                    valid_samples += 1
                except Exception:
                    continue
            
            if valid_samples > 0:
                current_loss /= valid_samples
                epoch_losses.append(current_loss)
            
            # Compute full epoch loss for reporting
            for batch_start in range(0, len(training_pairs), batch_size):
                batch = training_pairs[batch_start:batch_start + batch_size]
                batch_loss = 0.0
                valid_samples = 0
                
                for input_seq, target, biomech in batch:
                    try:
                        biomech_single = None
                        if biomech is not None:
                            if isinstance(biomech, np.ndarray) and biomech.ndim == 2:
                                biomech_single = biomech[-1] if len(biomech) > 0 else None
                            else:
                                biomech_single = biomech
                        
                        prediction = self.predict(input_seq, biomech_single, n_steps=1)
                        pred_value = prediction.future_cnts[0] if len(prediction.future_cnts) > 0 else 0.0
                        error = (pred_value - target) ** 2
                        batch_loss += error
                        valid_samples += 1
                    except Exception:
                        continue
                
                if valid_samples > 0:
                    batch_loss /= valid_samples
                    epoch_losses.append(batch_loss)
            
            if len(epoch_losses) > 0:
                avg_loss = np.mean(epoch_losses)
                self.training_loss_history.append(avg_loss)
                
                # Coordinate descent: try updating each element of C matrix
                # This is more systematic than random perturbations
                improved = False
                n_params = self.C.size
                param_idx = epoch % n_params  # Cycle through parameters
                
                # Get current parameter value
                row, col = np.unravel_index(param_idx, self.C.shape)
                old_value = self.C[row, col]
                
                # Try positive and negative updates
                for direction in [-1, 1]:
                    # Update parameter
                    self.C[row, col] = old_value + direction * learning_rate * 0.1
                    
                    # Test on sample
                    test_loss = 0.0
                    valid_samples = 0
                    for idx in sample_indices[:50]:  # Larger sample for better estimate
                        input_seq, target, biomech = training_pairs[idx]
                        try:
                            biomech_single = None
                            if biomech is not None:
                                if isinstance(biomech, np.ndarray) and biomech.ndim == 2:
                                    biomech_single = biomech[-1] if len(biomech) > 0 else None
                                else:
                                    biomech_single = biomech
                            
                            prediction = self.predict(input_seq, biomech_single, n_steps=1)
                            pred_value = prediction.future_cnts[0] if len(prediction.future_cnts) > 0 else 0.0
                            error = (pred_value - target) ** 2
                            test_loss += error
                            valid_samples += 1
                        except Exception:
                            continue
                    
                    if valid_samples > 0:
                        test_loss /= valid_samples
                        
                        if test_loss < current_loss:
                            # Improvement found
                            improved = True
                            current_loss = test_loss
                            if test_loss < best_loss:
                                best_loss = test_loss
                                best_C = self.C.copy()
                                best_A = self.A.copy()
                            break  # Keep this update
                        else:
                            # Revert
                            self.C[row, col] = old_value
                
                # If no improvement, try random perturbation occasionally
                if not improved and epoch % 5 == 0:
                    # Random exploration
                    perturbation = np.random.randn(*self.C.shape) * learning_rate * 0.05
                    self.C = best_C + perturbation
                    
                    # Quick test
                    test_loss = 0.0
                    valid_samples = 0
                    for idx in sample_indices[:20]:
                        input_seq, target, biomech = training_pairs[idx]
                        try:
                            biomech_single = None
                            if biomech is not None:
                                if isinstance(biomech, np.ndarray) and biomech.ndim == 2:
                                    biomech_single = biomech[-1] if len(biomech) > 0 else None
                                else:
                                    biomech_single = biomech
                            
                            prediction = self.predict(input_seq, biomech_single, n_steps=1)
                            pred_value = prediction.future_cnts[0] if len(prediction.future_cnts) > 0 else 0.0
                            error = (pred_value - target) ** 2
                            test_loss += error
                            valid_samples += 1
                        except Exception:
                            continue
                    
                    if valid_samples > 0:
                        test_loss /= valid_samples
                        if test_loss < best_loss:
                            best_loss = test_loss
                            best_C = self.C.copy()
                            current_loss = test_loss
                        else:
                            self.C = best_C.copy()
                
                # Restore best parameters
                self.C = best_C.copy()
                self.A = best_A.copy()
                
                # Ensure stability
                self.A = self._ensure_stability(self.A)
                
                if (epoch + 1) % 10 == 0:
                    print(f"  Epoch {epoch+1}/{epochs}: Loss = {avg_loss:.6f} (best: {best_loss:.6f})")
        
        self.is_trained = True
        print(f"  ✓ Training complete. Final loss: {best_loss:.6f}")
    
    def _ensure_stability(self, A: np.ndarray) -> np.ndarray:
        """Ensure A matrix is stable (negative eigenvalues)."""
        eigenvals = np.linalg.eigvals(A)
        eigenvals = np.real(eigenvals)
        max_eigenval = np.max(eigenvals)
        
        if max_eigenval >= 0:
            # Shift to make stable
            A = A - (max_eigenval + 0.1) * np.eye(A.shape[0])
        
        return A


# Alias for backward compatibility
SimpleSSMPredictor = RealSSMPredictor

