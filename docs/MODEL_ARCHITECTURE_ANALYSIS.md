# Model Architecture Analysis for Nociceptive AI

## TL;DR Recommendation

| Component | Best Fit | Runner-Up | Avoid |
|-----------|----------|-----------|-------|
| **Safe State Predictor (x̂_t)** | **State-Space Model** | Transformer | RNN |
| **NFM Encoder** | **State-Space Model** | Transformer | LLM |
| **Pain Trajectory Prediction** | **State-Space Model** | RNN | LLM |
| **AMM Memory Retrieval** | **Transformer (attention)** | None | RL |
| **Policy/Adaptation** | **RL (PPO/SAC)** | None | LLM |
| **Narrative Generation** | **LLM** | None | SSM |

**Overall winner for core CNT: State-Space Models (Mamba/S4)**

---

## Analysis by Architecture

### 1. State-Space Models (S4, Mamba) — ⭐ RECOMMENDED

**What they are**: Models that learn latent state dynamics via structured matrices, enabling efficient long-sequence processing.

```
x_{t+1} = A·x_t + B·u_t    (state evolution)
y_t = C·x_t + D·u_t        (observation)
```

**Why they fit Nociceptive AI:**

| Requirement | SSM Fit |
|-------------|---------|
| **Temporal sequences** | ✅ Designed for sequences |
| **Physical dynamics** | ✅ Biomechanics has underlying physics; SSMs model dynamics naturally |
| **Long-range dependencies** | ✅ O(N) complexity, handles long gait cycles |
| **Real-time inference** | ✅ Very efficient (recurrent at inference) |
| **Structured outputs** | ✅ Outputs interpretable states |
| **Data efficiency** | ✅ Inductive bias toward dynamics helps with limited data |

**Key insight**: Biomechanics is a **dynamical system**. SSMs are literally designed to model dynamical systems.

```python
# S4/Mamba for Safe State Prediction
class SafeStateSSM(nn.Module):
    def __init__(self, d_model=64, d_state=16, n_layers=4):
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state) for _ in range(n_layers)
        ])
        self.output_head = nn.Linear(d_model, d_model)
    
    def forward(self, x_sequence):
        # x_sequence: (batch, time, features)
        h = x_sequence
        for layer in self.layers:
            h = layer(h)
        return self.output_head(h)  # Predicted safe state
```

**Pros:**
- Natural fit for biomechanical dynamics
- Efficient inference (important for real-time rehab)
- Handles long sequences (full gait cycles, multi-minute sessions)
- State-space formulation is interpretable
- Works well with smaller datasets

**Cons:**
- Newer architecture (less community knowledge)
- May need custom implementation

---

### 2. Transformers — Good for Memory/Attention, Not Core

**What they are**: Attention-based models that compute pairwise relationships between all positions.

**Where they fit in Nociceptive AI:**

| Component | Transformer Fit |
|-----------|-----------------|
| Core CNT prediction | ⚠️ Works but overkill |
| AMM memory retrieval | ✅ Excellent (attention over episodes) |
| Multi-patient learning | ✅ Can attend across patient histories |
| Narrative generation | ✅ If using LLM for explanations |

**Key insight**: Transformers excel at **retrieval and comparison**. Use them for AMM, not for dynamics.

```python
# Transformer for AMM Episodic Retrieval
class EpisodicRetriever(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2):
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_heads),
            num_layers=n_layers
        )
        
    def forward(self, query_episode, memory_bank):
        # query_episode: current situation
        # memory_bank: stored past episodes
        # Returns: relevant memories via attention
        combined = torch.cat([query_episode.unsqueeze(0), memory_bank], dim=0)
        attended = self.encoder(combined)
        return attended[0]  # Query enriched with relevant memories
```

**Pros:**
- Excellent for memory retrieval
- Can learn complex relationships
- Pre-trained models available

**Cons:**
- O(N²) complexity — inefficient for long sequences
- Requires more data than SSMs
- Not a natural fit for physics/dynamics

---

### 3. RNNs (LSTM/GRU) — Viable but Outdated

**What they are**: Sequential models with hidden state.

**Assessment for Nociceptive AI:**

| Aspect | RNN Fit |
|--------|---------|
| Sequential processing | ✅ Yes |
| Long-range dependencies | ⚠️ Struggles beyond ~100 steps |
| Training efficiency | ❌ Sequential, slow |
| State interpretability | ⚠️ Hidden state is opaque |
| Community support | ✅ Well-understood |

**Verdict**: SSMs are strictly better for this use case. RNNs only make sense if you need maximum simplicity.

```python
# LSTM baseline (for comparison)
class SimpleLSTMPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out)
```

**Pros:**
- Simple, well-understood
- Works for shorter sequences
- Easy to implement

**Cons:**
- Struggles with long sequences
- Sequential training (slow)
- Superseded by SSMs

---

### 4. Reinforcement Learning — For Policy, Not Prediction

**What it is**: Learning to take actions that maximize cumulative reward.

**Where it fits:**

| Component | RL Fit |
|-----------|--------|
| Safe State Prediction | ❌ Wrong paradigm |
| CNT computation | ❌ Wrong paradigm |
| Policy/Action selection | ✅ Exactly right |
| Behavioral adaptation | ✅ Core use case |

**Key insight**: RL is for **decision-making**, not **prediction**. Use RL downstream of CNT for action selection.

```python
# RL for CNT-constrained policy (Equation 4)
class CNTConstrainedPPO:
    def __init__(self, state_dim, action_dim, cnt_threshold=0.6):
        self.policy = PPOPolicy(state_dim, action_dim)
        self.cnt_predictor = SafeStateSSM(...)  # SSM predicts CNT
        self.tau = cnt_threshold
        self.lambda_cnt = 0.1  # Lagrange multiplier
    
    def get_action(self, state):
        action = self.policy(state)
        predicted_cnt = self.cnt_predictor(state, action)
        
        # Reject actions that would cause high CNT
        if predicted_cnt > self.tau:
            action = self.modify_action_for_safety(action)
        return action
    
    def update(self, batch):
        # Standard PPO + CNT constraint penalty
        policy_loss = self.ppo_loss(batch)
        cnt_violation = relu(batch.cnt - self.tau).mean()
        
        total_loss = policy_loss + self.lambda_cnt * cnt_violation
        return total_loss
```

**Verdict**: Use RL for the Adaptive Behavior Layer, not for NFM.

---

### 5. LLMs — For Narratives Only

**What they are**: Large language models trained on text.

**Where they fit:**

| Component | LLM Fit |
|-----------|---------|
| CNT computation | ❌ Wrong modality |
| Safe state prediction | ❌ Wrong modality |
| Narrative generation | ✅ Perfect |
| Clinical explanations | ✅ Perfect |
| User interface | ✅ Natural language |

**Key insight**: LLMs are for **language**, not **numerical signals**. Use them only for human-facing explanations.

```python
# LLM for narrative generation (separate from core CNT)
class NarrativeGenerator:
    def __init__(self, model="mistral-7b"):
        self.llm = load_model(model)
    
    def generate_explanation(self, cnt_output):
        prompt = f"""
        CNT Analysis:
        - Overall CNT: {cnt_output.cnt_scalar:.2f}
        - Dominant source: {cnt_output.dominant_source}
        - Tier contributions: {cnt_output.tier_contributions}
        
        Generate a clinical explanation of this nociceptive pattern.
        """
        return self.llm.generate(prompt)
```

**Verdict**: LLMs are a great **add-on** for explainability but should not be the core model.

---

## Recommended Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    NOCICEPTIVE AI MODEL STACK                               │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │ LAYER 1: NFM Core — State-Space Model (Mamba/S4)                     │   │
│  │                                                                       │   │
│  │  Biomechanical     ┌──────────────┐      ┌──────────────┐            │   │
│  │  Sequence     ────▶│   Mamba      │─────▶│ Safe State   │            │   │
│  │  x_{1:T}           │   Encoder    │      │ x̂_t          │            │   │
│  │                    └──────────────┘      └──────────────┘            │   │
│  │                           │                     │                     │   │
│  │                           ▼                     ▼                     │   │
│  │                    ┌──────────────┐      ┌──────────────┐            │   │
│  │                    │   Latent     │      │   CNT        │            │   │
│  │                    │   z_t        │      │   c_t        │            │   │
│  │                    └──────────────┘      └──────────────┘            │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │ LAYER 2: AMM Memory — Transformer Attention                          │   │
│  │                                                                       │   │
│  │  Current Episode ────▶ Cross-Attention ◀──── Stored Episodes         │   │
│  │                              │                                        │   │
│  │                              ▼                                        │   │
│  │                    ┌──────────────┐                                   │   │
│  │                    │   Priors     │                                   │   │
│  │                    │   p(c|s,a)   │                                   │   │
│  │                    └──────────────┘                                   │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │ LAYER 3: Policy — Reinforcement Learning (PPO/SAC)                   │   │
│  │                                                                       │   │
│  │  State + Priors ────▶ π(a|s, AMM) ────▶ Action                       │   │
│  │                              │                                        │   │
│  │                    subject to: c_t ≤ τ                                │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │ LAYER 4: Explanation — LLM (Optional)                                │   │
│  │                                                                       │   │
│  │  CNT Output ────▶ LLM ────▶ Clinical Narrative                       │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Why State-Space Models Win for Core CNT

### Argument 1: Physics Alignment

Biomechanics is governed by differential equations:
```
M·q̈ + C·q̇ + K·q = F    (musculoskeletal dynamics)
```

State-space models directly represent this:
```
x_{t+1} = A·x_t + B·u_t    (discrete-time dynamics)
```

This **inductive bias** helps the model learn correct patterns faster.

### Argument 2: Efficiency

| Model | Complexity | Inference Time (100 steps) |
|-------|------------|---------------------------|
| Transformer | O(N²) | ~10ms |
| LSTM | O(N) | ~5ms |
| Mamba/S4 | O(N) | ~1ms |

Real-time rehabilitation needs fast inference.

### Argument 3: Data Efficiency

SSMs learn faster from small datasets because the state-space structure regularizes learning:

| Model | Data Needed for Good Performance |
|-------|----------------------------------|
| LLM/Transformer | 100K+ sequences |
| LSTM | 10K+ sequences |
| SSM (Mamba/S4) | 1K-5K sequences |

Biomechanical data is expensive. SSMs are efficient.

### Argument 4: Interpretability

SSM states have physical meaning:
- State dimensions can correspond to position, velocity, stress
- Dynamics matrix A reveals system behavior
- Easier to validate against biomechanics knowledge

---

## Implementation Roadmap

### Phase 1: SSM-based Safe State Predictor

```python
# Use Mamba for the core predictor
from mamba_ssm import Mamba

class SafeStateMamba(nn.Module):
    def __init__(
        self,
        d_input: int = 12,      # stress, strain, shear, forces, etc.
        d_model: int = 64,
        d_state: int = 16,
        n_layers: int = 4,
    ):
        super().__init__()
        self.input_proj = nn.Linear(d_input, d_model)
        
        self.mamba_layers = nn.ModuleList([
            Mamba(d_model=d_model, d_state=d_state)
            for _ in range(n_layers)
        ])
        
        self.output_proj = nn.Linear(d_model, d_input)
        
    def forward(self, x):
        # x: (batch, time, d_input)
        h = self.input_proj(x)
        
        for layer in self.mamba_layers:
            h = layer(h) + h  # Residual
        
        x_hat = self.output_proj(h)
        return x_hat  # Predicted safe state
    
    def compute_cnt(self, x_observed, x_predicted):
        # CNT = prediction error
        error = torch.norm(x_observed - x_predicted, dim=-1)
        return torch.sigmoid(error - 0.5)  # Normalized to [0, 1]
```

### Phase 2: Transformer-based Memory

```python
class EpisodicMemoryTransformer(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2, max_episodes=100):
        super().__init__()
        self.episode_encoder = nn.Linear(d_model, d_model)
        
        self.cross_attention = nn.MultiheadAttention(d_model, n_heads)
        
        self.prior_head = nn.Linear(d_model, 1)  # Predict expected CNT
        
    def forward(self, query_episode, memory_bank):
        # query_episode: (1, d_model)
        # memory_bank: (n_episodes, d_model)
        
        q = self.episode_encoder(query_episode)
        k = v = memory_bank
        
        attended, weights = self.cross_attention(q, k, v)
        
        prior_cnt = self.prior_head(attended)
        
        return prior_cnt, weights  # Expected CNT + attention weights
```

### Phase 3: RL Policy

```python
from stable_baselines3 import PPO

class CNTConstrainedEnv(gym.Env):
    def __init__(self, digital_twin, nfm, cnt_threshold=0.6):
        self.dkt = digital_twin
        self.nfm = nfm
        self.tau = cnt_threshold
        
    def step(self, action):
        # Simulate
        next_state = self.dkt.simulate(action)
        cnt = self.nfm.compute_cnt(next_state)
        
        # Reward with CNT penalty
        task_reward = self.compute_task_reward(next_state)
        cnt_penalty = max(0, cnt - self.tau)
        
        reward = task_reward - 0.5 * cnt_penalty
        
        return next_state, reward, done, info

# Train
env = CNTConstrainedEnv(dkt, nfm)
policy = PPO("MlpPolicy", env)
policy.learn(total_timesteps=100000)
```

---

## Summary Decision Matrix

| Question | Answer |
|----------|--------|
| **What model for CNT core?** | State-Space Model (Mamba) |
| **What model for memory?** | Transformer (cross-attention) |
| **What model for policy?** | RL (PPO/SAC) |
| **What model for narratives?** | LLM (optional) |
| **Should I use a single model?** | No — hybrid architecture |
| **Why not just use a Transformer?** | Inefficient, needs too much data |
| **Why not just use RL?** | RL is for decisions, not prediction |

---

## References

- **Mamba**: Gu & Dao, 2023. "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
- **S4**: Gu et al., 2022. "Efficiently Modeling Long Sequences with Structured State Spaces"
- **State-Space in ML**: Smith et al., 2023. "Simplified State Space Layers for Sequence Modeling"

