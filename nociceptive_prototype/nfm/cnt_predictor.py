"""
CNT Sequence Predictor using State-Space Models (SSM)

Predicts future CNT trajectories from current CNT and biomechanical state.
Uses self-supervised learning from rule-based CNT sequences.

Architecture: Simplified SSM (Mamba/S4-inspired) for efficient sequence modeling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

# Try to import real SSM, fall back to simple one
try:
    from nociceptive_prototype.nfm.real_ssm_predictor import RealSSMPredictor
    USE_REAL_SSM = True
except ImportError:
    USE_REAL_SSM = False


@dataclass
class CNTPrediction:
    """Predicted CNT trajectory."""
    future_cnts: np.ndarray  # Predicted CNT values
    future_times: np.ndarray  # Time points
    confidence: np.ndarray  # Confidence scores (0-1)
    horizon: float  # Prediction horizon in seconds


class SimpleSSMPredictor:  # Keep for backward compatibility
    """
    Simplified State-Space Model for CNT prediction.
    
    This is a lightweight implementation suitable for initial testing.
    For production, consider using Mamba or S4 models.
    """
    
    def __init__(
        self,
        state_dim: int = 8,
        hidden_dim: int = 16,
        prediction_horizon: float = 1.0,  # seconds
        dt: float = 0.01,  # time step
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
        
        # State transition matrix (learned or initialized)
        self.A = np.eye(state_dim) * 0.9  # Decay
        self.B = np.random.randn(state_dim, 1) * 0.1  # Input matrix
        self.C = np.random.randn(1, state_dim) * 0.1  # Output matrix
        
        # Hidden state
        self.hidden_state = np.zeros(hidden_dim)
        
        # Training flag
        self.is_trained = False
    
    def encode_state(
        self,
        cnt_history: np.ndarray,
        biomechanical_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Encode current state from CNT history and biomechanical features.
        
        Args:
            cnt_history: Recent CNT values (last N time steps)
            biomechanical_features: Optional biomechanical features
            
        Returns:
            Encoded state vector
        """
        # Use recent CNT values
        if len(cnt_history) > self.state_dim:
            cnt_history = cnt_history[-self.state_dim:]
        
        state = np.zeros(self.state_dim)
        state[:len(cnt_history)] = cnt_history
        
        # Add features if available
        if biomechanical_features is not None:
            feature_start = len(cnt_history)
            feature_end = min(feature_start + len(biomechanical_features), self.state_dim)
            if feature_end > feature_start:
                state[feature_start:feature_end] = biomechanical_features[:feature_end - feature_start]
        
        return state
    
    def predict(
        self,
        cnt_history: np.ndarray,
        biomechanical_features: Optional[np.ndarray] = None,
        n_steps: Optional[int] = None,
    ) -> CNTPrediction:
        """
        Predict future CNT trajectory.
        
        Args:
            cnt_history: Recent CNT values
            biomechanical_features: Optional biomechanical features
            n_steps: Number of prediction steps (default: based on horizon)
            
        Returns:
            CNTPrediction object
        """
        if n_steps is None:
            n_steps = int(self.prediction_horizon / self.dt)
        
        # Encode current state
        current_state = self.encode_state(cnt_history, biomechanical_features)
        
        # Initialize prediction
        predicted_cnts = []
        predicted_times = []
        confidences = []
        
        state = current_state.copy()
        
        for i in range(n_steps):
            # State update: x_{t+1} = A * x_t + B * u_t
            # For now, assume no external input (u_t = 0)
            state = self.A @ state
            
            # Output: y_t = C * x_t
            predicted_cnt = (self.C @ state)[0]
            predicted_cnt = np.clip(predicted_cnt, 0.0, 1.0)  # CNT is 0-1
            
            predicted_cnts.append(predicted_cnt)
            predicted_times.append(i * self.dt)
            
            # Confidence decays over time
            confidence = np.exp(-i * self.dt / self.prediction_horizon)
            confidences.append(confidence)
        
        return CNTPrediction(
            future_cnts=np.array(predicted_cnts),
            future_times=np.array(predicted_times),
            confidence=np.array(confidences),
            horizon=self.prediction_horizon,
        )
    
    def train(
        self,
        cnt_sequences: list[np.ndarray],
        biomechanical_sequences: Optional[list[np.ndarray]] = None,
        epochs: int = 10,
        learning_rate: float = 0.01,
    ):
        """
        Train the predictor on CNT sequences.
        
        Args:
            cnt_sequences: List of CNT sequences (each is array of CNT values)
            biomechanical_sequences: Optional biomechanical feature sequences
            epochs: Number of training epochs
            learning_rate: Learning rate for gradient descent
        """
        # Simple training: learn to predict next step
        # This is a placeholder - real training would use backpropagation
        
        if len(cnt_sequences) == 0:
            return
        
        # For now, just mark as trained
        # Real implementation would:
        # 1. Compute prediction error
        # 2. Update A, B, C matrices via gradient descent
        # 3. Use proper SSM training (e.g., S4 training procedure)
        
        self.is_trained = True
        
        # Simple heuristic: adjust matrices based on observed patterns
        # This is a placeholder for real training
        avg_cnt = np.mean([np.mean(seq) for seq in cnt_sequences])
        
        # Adjust output matrix to match average CNT
        if avg_cnt > 0:
            self.C = self.C * (avg_cnt / np.abs(self.C).max())
        
        print(f"Training complete (placeholder implementation)")
        print(f"  Sequences: {len(cnt_sequences)}")
        print(f"  Average CNT: {avg_cnt:.3f}")


class CNTPredictor:
    """
    High-level CNT predictor interface.
    
    Wraps the SSM predictor and provides convenient methods.
    """
    
    def __init__(
        self,
        predictor: Optional[SimpleSSMPredictor] = None,
        history_length: int = 20,  # Number of past CNT values to use
        use_real_ssm: bool = True,
    ):
        """
        Initialize CNT predictor.
        
        Args:
            predictor: SSM predictor instance (creates default if None)
            history_length: How many past CNT values to use
            use_real_ssm: Use RealSSMPredictor if available
        """
        if predictor is None:
            if use_real_ssm and USE_REAL_SSM:
                self.predictor = RealSSMPredictor()
            else:
                self.predictor = SimpleSSMPredictor()
        else:
            self.predictor = predictor
        self.history_length = history_length
        self.cnt_history = []
        self.biomechanical_history = []
    
    def update(
        self,
        cnt: float,
        biomechanical_features: Optional[np.ndarray] = None,
    ):
        """
        Update predictor with new CNT value.
        
        Args:
            cnt: Current CNT value
            biomechanical_features: Optional biomechanical features
        """
        self.cnt_history.append(cnt)
        if len(self.cnt_history) > self.history_length:
            self.cnt_history.pop(0)
        
        if biomechanical_features is not None:
            self.biomechanical_history.append(biomechanical_features)
            if len(self.biomechanical_history) > self.history_length:
                self.biomechanical_history.pop(0)
    
    def predict_future(
        self,
        n_steps: Optional[int] = None,
    ) -> CNTPrediction:
        """
        Predict future CNT trajectory.
        
        Args:
            n_steps: Number of steps to predict (default: based on horizon)
            
        Returns:
            CNTPrediction object
        """
        if len(self.cnt_history) == 0:
            # Return default prediction
            return CNTPrediction(
                future_cnts=np.array([0.0]),
                future_times=np.array([0.0]),
                confidence=np.array([0.0]),
                horizon=self.predictor.prediction_horizon,
            )
        
        cnt_array = np.array(self.cnt_history)
        biomech_features = None
        if len(self.biomechanical_history) > 0:
            biomech_features = self.biomechanical_history[-1]
        
        return self.predictor.predict(
            cnt_array,
            biomech_features,
            n_steps=n_steps,
        )
    
    @classmethod
    def load(cls, model_path: str, history_length: int = 20) -> "CNTPredictor":
        """
        Load a trained predictor from file.
        
        Args:
            model_path: Path to saved model (.npz file)
            history_length: History length for the predictor
            
        Returns:
            CNTPredictor instance with loaded model
        """
        import numpy as np
        from pathlib import Path
        
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load model data
        data = np.load(str(model_path), allow_pickle=True)
        
        # Create predictor instance
        if USE_REAL_SSM:
            predictor = RealSSMPredictor(
                state_dim=int(data['state_dim']),
                hidden_dim=int(data['hidden_dim']),
                prediction_horizon=float(data['prediction_horizon']),
                dt=float(data['dt']),
            )
        else:
            predictor = SimpleSSMPredictor(
                state_dim=int(data['state_dim']),
                hidden_dim=int(data['hidden_dim']),
                prediction_horizon=float(data['prediction_horizon']),
                dt=float(data['dt']),
            )
        
        # Load matrices
        predictor.A = data['A']
        predictor.B = data['B']
        predictor.C = data['C']
        predictor.D = data['D']
        predictor.Q = data['Q']
        predictor.R = data['R']
        predictor.P0 = data['P0']
        predictor.is_trained = bool(data['is_trained'])
        
        if 'training_loss_history' in data:
            predictor.training_loss_history = data['training_loss_history'].tolist()
        
        return cls(predictor=predictor, history_length=history_length)
    
    def save(self, model_path: str):
        """
        Save the predictor to file.
        
        Args:
            model_path: Path to save model (.npz file)
        """
        import numpy as np
        from pathlib import Path
        
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        np.savez(
            str(model_path),
            A=self.predictor.A,
            B=self.predictor.B,
            C=self.predictor.C,
            D=self.predictor.D,
            Q=self.predictor.Q,
            R=self.predictor.R,
            P0=self.predictor.P0,
            state_dim=self.predictor.state_dim,
            hidden_dim=self.predictor.hidden_dim,
            prediction_horizon=self.predictor.prediction_horizon,
            dt=self.predictor.dt,
            is_trained=self.predictor.is_trained,
            training_loss_history=np.array(self.predictor.training_loss_history),
        )

