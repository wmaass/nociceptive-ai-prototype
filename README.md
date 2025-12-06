# Nociceptive AI Prototype v1 — Digital Knee Twin + NFM + AMM

## 1. Prototype Architecture

### 1.1 System Overview
The prototype fuses a physics-grade Digital Knee Twin (DKT) with a Nociceptive Foundation Model (NFM), an Artificial Mental Model (AMM) for memory and priors, and an Adaptive Behavior Layer (ABL) that feeds motion adjustments back into the twin. Closed-loop learning hinges on three persistent stores:

- `DKT Data Lake (Parquet)`: stress/strain tensors, kinematics, metadata.
- `CNT Event Log (JSONL)`: CNT scalar, embedding, context, narrative.
- `AMM Vector Store (Chroma/PGVector)`: episodic embeddings, priors, cluster summaries.

### 1.2 Text-Based Architecture Diagram
```
                                           ┌───────────────────────────────┐
                                           │         USER DASHBOARD        │
                                           │-------------------------------│
                                           │ CNT timeline / stress maps    │
                                           │ Narrative + recommendations   │
                                           │ Memory clusters & replays     │
                                           └─────────────────┬─────────────┘
                                                             │ insights & controls
                                                             ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                             NOCICEPTIVE AI CLOSED LOOP                               │
│                                                                                      │
│  ┌────────────────────────────┐      biomech. signals      ┌───────────────────────┐  │
│  │  DIGITAL KNEE TWIN (DKT)   │ ─────────────────────────▶ │ NOCICEPTIVE FOUNDATION│  │
│  │----------------------------│                            │ MODEL (NFM)          │  │
│  │ OpenSim musculoskeletal    │                            │-----------------------│  │
│  │ FEBio/OpenKnees FE solver  │                            │ Multimodal encoder    │  │
│  │ Stress/strain/shear maps   │                            │ Latent nociceptive    │  │
│  │ Contact/friction metrics   │                            │ space (CNT embedding) │  │
│  └───────┬────────────────────┘                            │ CNT interpreter (LLM) │  │
│          │ simulation config                               └───────┬──────────────┘  │
│          ▼                                                             │ CNT events  │
│  ┌────────────────────────────┐                                        ▼             │
│  │ ADAPTIVE BEHAVIOR LAYER    │ ◀────────────────────────────────┐ ┌──────────────┐  │
│  │----------------------------│  updated motion parameters        │ │ ARTIFICIAL  │  │
│  │ CNT-aware motion planner   │                                    │ │ MENTAL MODEL│  │
│  │ PPO/SAC agent (optional)   │  avoidance heuristics, priors     │ │ (AMM)       │  │
│  │ Constraint optimizer       │ ◀──────────────────────────────────┘ │--------------│  │
│  └───────────┬────────────────┘                                      │ Episodic mem │  │
│              │                                                        │ Similarity   │  │
│              └──────────── feedback loop ─────────────────────────────┤ clustering   │  │
│                                                                       │ Nociceptive  │  │
│                                                                       │ priors       │  │
│                                                                       └─────┬────────┘  │
│                                                                             │ prior bias │
└─────────────────────────────────────────────────────────────────────────────┴───────────┘

Legend:
- Bold arrows: primary signal flow (DKT → NFM → AMM → ABL → DKT).
- Secondary arrows: insight surfaces (Dashboard) and memory-driven priors (AMM → ABL/NFM).
```

### 1.3 Module Notes
| Module | Responsibilities | Key Interfaces |
| --- | --- | --- |
| Digital Knee Twin | Runs OpenSim musculoskeletal simulations and FEBio/OpenKnees FE analysis. Outputs synchronized kinematics and tissue-level tensors. | Consumes motion plans from ABL; exports Parquet datasets with stress, strain, shear, contact maps. |
| Data Pipeline | Normalizes simulation outputs, tags context (gait, rehab task), persists as Parquet/JSONL, pushes to message bus (e.g., RabbitMQ/Kafka-lite). | Upstream DKT sensors/loggers; downstream NFM batches. |
| NFM | Multimodal encoder (mechanical tensors + temporal context) producing CNT scalar + embedding; LLM-invocation for narrative explanation. | Reads tensors from pipeline, writes CNT event records to log + vector store. |
| AMM | Episodic store (embedding + context) with consolidation (k-medoids/HDBSCAN) to build nociceptive priors; exposes retrieval API. | Ingests CNT events, shares priors/heuristics with ABL and optional analyst dashboards. |
| Adaptive Behavior Layer | Converts priors into motion constraints, runs CNT-aware optimization or RL policy, and feeds updated joint trajectories into DKT. | Consumes priors, stress forecasts, and emits motion instructions plus interpretability cues. |
| User Dashboard | Dash/Next.js application showing real-time CNT curve, stress maps, narratives, and memory clusters; can schedule runs and annotate anomalies. | REST/WebSocket endpoints from NFM/AMM/ABL microservices. |

## 2. Phase-1 Implementation Plan (4 Weeks)

### Sprint 1 — Foundations & Digital Twin Setup
- **Goals**: Environment reproducibility, runnable baseline DKT, first tensor exports.
- **Work**:
  - Install OpenSim + containerized FEBio/OpenKnees; script parameterized knee import.
  - Run gait + flex/extension simulations, export stress/strain/shear/contact to NumPy/Parquet.
  - Stand up minimal Python repo with `dkt/`, `data_pipeline/`, `dashboards/` packages and CI smoke tests.
- **Deliverables**: `/dkt/` module with simulation orchestrators, 5–20 sample FE datasets, infra docs (Docker, conda).  
  _Status_: Implemented `dkt/` package (`config.py`, pluggable `DigitalKneeTwin`, CLI) plus `scripts/run_dkt_sim.py` to batch-generate datasets. Sample outputs stored in `data/dkt_samples/` (JSONL by default; Parquet when `pandas`/`pyarrow` available). OpenSim/FEBio hooks are exposed via `--provider opensim_febio` which calls a runner script (stub provided at `scripts/opensim_febio_stub.py`) so real engines can be substituted without touching CNT code.

### Sprint 2 — NFM v0.1 (CNT Model)
- **Goals**: Deterministic CNT indicator + embeddings + basic LLM narrative.
- **Work**:
  - Implement CNT raw score `f(tensors)` (weighted stress/strain/shear), threshold activation, sensitization (decaying threshold).
  - Build small MLP encoder that produces 64–128D embeddings; store exemplar weights (`nfm/cnt_embedding.pkl`).
  - Integrate MedLLaMA/Mistral-Med prompt chain for textual explanation given context + CNT stats.
  - Emit JSON samples `cnt_event.json` capturing CNT scalar, embedding, context, narrative.
- **Deliverables**: `nfm/cnt_model.py`, serialized embedding weights, narrative generation service stub.

### Sprint 3 — AMM v0.1 (Episodic Memory + Consolidation)
- **Goals**: Persist CNT episodes, cluster similar events, surface nascent priors.
- **Work**:
  - Wire CNT event ingestion into Chroma/PGVector and time-series store.
  - Implement consolidation job (daily) running k-medoids/HDBSCAN once >=6 episodes per context exist.
  - Define nociceptive prior schema with thresholds + qualitative tags.
  - Surface priors via REST API for ABL/Dashboard.
- **Deliverables**: `amm/memory.py`, `amm/consolidation.py`, sample priors JSON, dashboards seeded with cluster screenshots.

### Sprint 4 — Minimal Dashboard + Evaluation Loop
- **Goals**: Visual analytics + closed-loop dry run (no RL adaptation yet).
- **Work**:
  - Build Dash/Next.js UI pages: CNT timeline, stress map viewer, episodic memory table, 2D UMAP cluster plot.
  - Implement scenario runner comparing normal gait vs. ACL-deficient vs. meniscus overload; log CNT responses.
  - Execute Closed-Loop Test (CUT): DKT ↔ NFM ↔ AMM ↔ static heuristic ABL, verify interpretability outputs.
- **Deliverables**: `dashboard/` app with streaming CNT graphs + narrative view, test report (5–10 use cases) showing CNT elevation on pathological runs, Phase-1 Prototype v0.1 tag.

## 3. Integration Plan — OpenSim, PyBullet, FE Engine

| Phase | Goals | Key Tasks | Deliverables |
| --- | --- | --- | --- |
| **Phase A — OpenSim Digital Twin** | Replace the synthetic stress generator with OpenSim outputs. | 1. Containerize OpenSim 4.x (Ubuntu + macOS support) and bundle OpenKnees parameter sets. 2. Implement `dkt/providers/opensim_runner.py` that accepts motion plans (JSON) and emits joint torques, muscle forces, and contact data. 3. Convert OpenSim outputs to `StressFrame` compatible tensors (Parquet) with metadata. 4. Validate by replaying baseline gait cycles (normal, ACL-deficient) and comparing to literature values. | • OpenSim Dockerfile + install scripts<br>• `opensim_runner.py` service with CLI<br>• Sample Parquet tensor exports per scenario |
| **Phase B — PyBullet Rapid Environment** | Provide a lightweight RL sandbox aligned with the Digital Twin. | 1. Build a PyBullet knee rig mirroring joint DOF and constraints; share calibration YAML with OpenSim. 2. Extend Adaptive Behavior Layer to control PyBullet for fast policy iteration, exporting candidate motions to OpenSim for verification. 3. Implement telemetry bridge translating PyBullet forces into approximate stress proxies. 4. Produce calibration notebook quantifying PyBullet→OpenSim deltas. | • `dkt/providers/pybullet_env.py` + training script<br>• Shared calibration configs<br>• Report/plots comparing PyBullet and OpenSim metrics |
| **Phase C — FE Engine (FEBio/OpenKnees)** | Integrate tissue-level stress computation. | 1. Containerize FEBio/OpenKnees solver with scripted mesh prep and boundary condition ingestion from OpenSim results. 2. Create `dkt/providers/fe_engine.py` orchestrating FE runs and handling job queueing for multi-minute solves. 3. Normalize FE outputs (MPa, %strain) into NFM tensor schema; add downsampling/resampling utilities. 4. Add regression tests comparing FE-derived CNT trajectories against synthetic baselines. | • FE orchestration scripts & configs<br>• NFM ingestion adapters for FE tensors<br>• Validation dataset + CNT comparison plots |
| **Phase D — Unified Orchestration & Monitoring** | Make engines swappable and observable. | 1. Introduce provider registry (`dkt/config/providers.yaml`) so `DigitalKneeTwin` picks OpenSim, PyBullet, or FE via config flag. 2. Add health checks, telemetry hooks, and dashboard status cards showing engine availability/latency. 3. Extend CI to run short smoke tests for each provider (synthetic-only for PRs, full engines in nightly jobs). 4. Document rollout procedure and fallback strategies. | • Config-driven DKT runtime<br>• Monitoring endpoints + dashboard widgets<br>• CI scripts exercising each provider |

### Additional Considerations
- **Resource Management**: FE solves are heavy; run asynchronously with caching and queue prioritization, while PyBullet/OpenSim operate synchronously for near-real-time loops.
- **Data Interop**: Enforce consistent units and tensor shapes via a `data_pipeline/normalizers.py` module to keep NFM decoupled from upstream engines.
- **Licensing & Distribution**: Clarify redistribution rights for OpenSim/FEBio assets; provide scripts to download dependencies rather than checking binaries into the repo.
- **Testing Strategy**: Keep the current synthetic simulator for CI/unit tests so contributors without heavy dependencies can still iterate quickly.

## 4. Running the Standalone Repo

```bash
cd nociceptive-ai-prototype
pip install -r dkt/requirements.txt
python -m nociceptive_prototype.app --provider opensim_febio \
  --opensim-runner scripts/opensim_febio_stub.py \
  --config dkt/providers/opensim_pipeline.local.json \
  --patient-id PAT-001
```

The `pip install` step is optional but required for Parquet exports (`pandas`, `pyarrow`). Always run it as a standalone command—copying a shell comment (e.g., `# optional`) onto the same line causes `zsh` to treat the `#` as a history substitution and throw `unknown file attribute` errors.

### Patienten verwalten
```bash
python scripts/patient_admin.py list
python scripts/patient_admin.py show PAT-001
python -m nociceptive_prototype.cli priors PAT-001
```

Patienten- und KneeTwin-Konfigurationen liegen unter `data/patients/`. Jede Simulation und jeder CNT-Event sollte mit `--patient-id` ausgeführt werden, damit Episoden und Priors pro Person gespeichert werden.

### Simulationen als Batch laufen lassen
```bash
# Einfache Variante mit patient-id
python scripts/run_dkt_sim.py --scenarios normal acl_deficient meniscus_overload --repeats 3 --patient-ids PAT-001

# Mehrere Jobs aus einer JSON-Datei (z. B. configs/patient_batch.json)
python scripts/run_dkt_sim.py --batch-file configs/patient_batch.json
```

### REST API (FastAPI, optional)
```bash
cd nociceptive-ai-prototype
uvicorn fastapi_app:app --reload --port 8099
# dann z.B.
curl http://localhost:8099/patients
curl http://localhost:8099/patients/PAT-001/cnt/priors
```
