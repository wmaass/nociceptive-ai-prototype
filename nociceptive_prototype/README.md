# Nociceptive AI Prototype (Runnable Stub)

This folder hosts a lightweight, fully runnable prototype that mimics the Digital Knee Twin → Nociceptive Foundation Model → Artificial Mental Model → Dashboard loop. It uses purely synthetic data so it can be executed without biomechanical toolchains while still honoring the system boundaries defined in `NOCICEPTIVE_AI_PROTOTYPE.md`.

## Components
- `dkt/simulator.py`: Parametric Digital Knee Twin stub that generates stress/strain/shear tensors for defined gait scenarios.
- `nfm/cnt_model.py`: Computes CNT scalars, embeddings, and textual narratives from simulator output.
- `amm/memory.py`: Persists CNT episodes, performs naive consolidation, exposes priors.
- `dashboard/cli.py`: Console dashboard that plots CNT timelines, stress aggregates, and cluster summaries.
- `app.py`: Orchestrates the closed loop and shows how the Adaptive Behavior Layer would feed corrections back into the Digital Twin.

## Quick Start
```bash
python -m nociceptive_prototype.app \
  --scenarios normal acl_deficient meniscus_overload \
  --patient-id PAT-001
```

The script will:
1. Run the Digital Twin stub for each scenario.
2. Evaluate CNT metrics + narratives.
3. Persist episodes and derive nociceptive priors.
4. Emit Adaptive Behavior suggestions and render a textual dashboard snapshot.

Episodes are stored unter `data/<patient_id>/cnt_events.jsonl`, und konsolidierte Priors liegen in `data/<patient_id>/prior_summary.json`. Zusätzlich entsteht ein globaler Log (`data/global/...`) für aggregierte Auswertungen.

## Web Dashboard UI
1. Generate or update CNT events via the quick-start command above.
2. Launch the lightweight dashboard server (no extra dependencies):
   ```bash
   python -m nociceptive_prototype.dashboard.ui_server --port 8080
   ```
3. Open `http://localhost:8080` to view the CNT timeline, nociceptive priors table, and recent narratives.  
   The page auto-refreshes every 4 seconds and reads directly from the stored JSON artifacts, so rerunning the simulation immediately updates the UI.

## Extending
- Replace `DigitalKneeTwin.simulate()` with OpenSim/FEBio bindings.
- Swap `CNTModel` logic with the actual tensor encoder or connect to a model server.
- Point `EpisodicMemory` at Chroma/PGVector and upgrade `DashboardCLI` to Dash/Next.js once UI work begins.
