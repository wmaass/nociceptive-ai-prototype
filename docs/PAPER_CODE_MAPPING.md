# Paper ↔ Code Quick Reference

## Equations to Code Mapping

### Equation (1): CNT Definition
```
c_t = f_θ(x_t, x̂_t, s_t)
```

| Symbol | Meaning | Code Location |
|--------|---------|---------------|
| `c_t` | CNT scalar/vector | `CNTOutput.cnt_scalar` |
| `x_t` | Observed biomechanical state | `SimulationResult.frames` |
| `x̂_t` | Predicted safe state | `SafeStatePredictor.predict()` |
| `s_t` | Context (task, pathology, phase) | `Context` dataclass |
| `f_θ` | CNT function with nociceptor properties | `CNTFunction.compute()` |

**Implementation**: `nociceptive_prototype/nfm/cnt_function.py`

---

### Equation (2): NFM Multi-Task Loss
```
L_NFM = λ₁L_cnt + λ₂L_event + λ₃L_repr + λ₄L_cal
```

| Loss | Purpose | Code |
|------|---------|------|
| `L_cnt` | CNT intensity regression | `nn.MSELoss` on `(ĉ_t, c_t)` |
| `L_event` | Event type classification | `nn.CrossEntropyLoss` on event logits |
| `L_repr` | Metric structure in latent space | `TripletMarginLoss` on `z_t` |
| `L_cal` | Calibrated uncertainty | Custom `CalibrationLoss` |

**Implementation**: `nociceptive_prototype/nfm/loss.py`

---

### Equation (3): AMM Consolidation
```
p(z | risk) and p(c̃ | s, a)
```

| Distribution | Meaning | Code |
|--------------|---------|------|
| `p(z \| risk)` | Latent space risk clusters | `GaussianMixture` from HDBSCAN |
| `p(c̃ \| s, a)` | Predictive CNT prior | `NociceptivePrior.cnt_distribution` |

**Implementation**: `nociceptive_prototype/amm/consolidation.py`

---

### Equation (4): Policy Optimization
```
max_π E[Σr_t] s.t. c̃_t ≤ τ (soft/hard)
```

| Component | Meaning | Code |
|-----------|---------|------|
| `π(a\|s, AMM)` | CNT-aware policy | `CNTConstrainedPolicy` |
| `τ` | CNT threshold | `cnt_threshold_soft`, `cnt_threshold_hard` |
| Constraint | Lagrangian relaxation | `lambda_cnt * relu(c_t - tau)` |

**Implementation**: `nociceptive_prototype/policy/constrained_policy.py`

---

## Paper Sections to Code

| Section | Topic | Primary Code |
|---------|-------|--------------|
| §4 | System Architecture | `nociceptive_prototype/app.py` |
| §5 | Digital Knee Twin | `dkt/simulator.py`, `dkt/providers/` |
| §5.1 | Biomechanics Stack | `dkt/providers/opensim_febio.py` |
| §5.2 | Parameterized Conditions | `dkt/config.py`, `PhysiologyParams` |
| §6 | NFM | `nociceptive_prototype/nfm/` |
| §6.1 | NFM Inputs/Outputs | `NFMEncoder`, `CNTOutput` |
| §6.2 | Learning Objectives | `NFMLoss` |
| §7 | AMM | `nociceptive_prototype/amm/` |
| §7.1 | Episodic Memory | `EpisodicStore` |
| §7.2 | Consolidation | `MemoryConsolidator` |
| §7.3 | Behavioral Biasing | `CNTConstrainedPolicy` |
| §8 | Evaluation | `nociceptive_prototype/evaluation/` |
| §8.1 | CNT Reliability | `CNTReliabilityEvaluator` |
| §8.2 | Behavioral Adaptation | `BehavioralAdaptationEvaluator` |
| §8.3 | Human-AI Comparison | `HumanAIComparator` |
| §9 | Dataset | `nociceptive_prototype/dataset/` |

---

## Figure Generation

| Figure | Description | Script |
|--------|-------------|--------|
| Fig 1 | Architecture diagram | Manual (TikZ/draw.io) |
| Fig 2 | CNT timeline example | `scripts/generate_figures.py --fig cnt_timeline` |
| Fig 3 | AMM cluster visualization | `scripts/generate_figures.py --fig amm_clusters` |
| Fig 4 | Policy adaptation curve | `scripts/generate_figures.py --fig adaptation` |
| Fig 5 | Human-AI comparison | `scripts/generate_figures.py --fig human_comparison` |

---

## Ablation Studies (Appendix A.2)

| Ablation | Config Flag | Expected Result |
|----------|-------------|-----------------|
| Without AMM | `--no-amm` | No memory bias, slower adaptation |
| Without predictive discrepancy | `--no-predictive` | CNT = raw mechanical only |
| Simplified CNT mapping | `--simple-cnt` | Linear instead of nociceptor props |

**Run ablations**:
```bash
python experiments/ablations/run_all.py --output results/ablations/
```

---

## Quick Start Commands

```bash
# 1. Generate dataset
python scripts/generate_dataset.py \
  --scenarios normal acl_deficient meniscus_overload \
  --param-sweep load_factor:0.8,1.0,1.2,1.4 \
  --repeats 5 \
  --output data/datasets/sweep_v1.parquet

# 2. Train NFM
python scripts/train_nfm.py \
  --dataset data/datasets/sweep_v1.parquet \
  --epochs 100 \
  --output models/nfm_v1.pt

# 3. Run evaluation
python scripts/run_evaluation.py \
  --protocol cnt_reliability \
  --model models/nfm_v1.pt \
  --output results/reliability_report.json

# 4. Run adaptation experiment
python scripts/run_evaluation.py \
  --protocol behavioral_adaptation \
  --episodes 100 \
  --patient-id PAT-001 \
  --output results/adaptation_PAT001.json
```

