from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from dkt.providers import resolve_provider
from nociceptive_prototype.amm.memory import EpisodicMemory, NociceptivePrior
from nociceptive_prototype.dashboard.cli import DashboardCLI
from nociceptive_prototype.dkt.simulator import DigitalKneeTwin
from nociceptive_prototype.nfm.cnt_model import CNTEvent, CNTModel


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
        provider = resolve_provider(args.provider, **provider_kwargs)
    twin = DigitalKneeTwin(seed=args.seed, provider=provider)
    cnt_model = CNTModel()
    memory = EpisodicMemory(data_dir=data_dir)
    dashboard = DashboardCLI()

    adaptive_logs: List[str] = []
    for scenario in args.scenarios:
        simulation = twin.simulate(scenario=scenario, patient_id=args.patient_id)
        event = cnt_model.evaluate(simulation)
        memory.append(event)
        priors = memory.consolidate(patient_id=args.patient_id)
        adaptive_logs.append(_adaptive_response(event, priors))
        dashboard.render(memory.recent_events(patient_id=args.patient_id, limit=6), priors)

    print("\n=== Adaptive Behavior Suggestions ===")
    for log in adaptive_logs:
        print(log)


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
    patient_label = event.patient_id or "global"
    return f"{patient_label}:{event.scenario:>12} CNT {event.cnt:.2f} → {action}"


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
        choices=["synthetic", "opensim_febio"],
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
        "--patient-id",
        default="PAT-001",
        help="Patient identifier to simulate (default: PAT-001).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
