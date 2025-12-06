from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from dkt import DigitalKneeTwin
from dkt.export import write_jsonl, write_parquet
from dkt.providers import resolve_provider


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Digital Knee Twin simulations.")
    parser.add_argument("--scenario", default="normal", help="Scenario to simulate.")
    parser.add_argument("--steps", type=int, help="Number of steps (defaults to scenario config).")
    parser.add_argument("--duration", type=float, help="Duration in seconds (defaults to scenario config).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--out", type=str, default="data/dkt_runs", help="Output directory.")
    parser.add_argument("--format", choices=["parquet", "jsonl", "both"], default="parquet")
    parser.add_argument(
        "--provider",
        choices=["synthetic", "opensim_febio"],
        default="synthetic",
        help="Simulation provider backend.",
    )
    parser.add_argument(
        "--opensim-runner",
        help="Path to OpenSim/FEBio runner script/executable (used when provider=opensim_febio).",
    )
    parser.add_argument(
        "--opensim-config",
        "--config",
        dest="opensim_config",
        help="Path to OpenSim/FEBio pipeline config JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    result = twin.simulate(args.scenario, steps=args.steps, duration_s=args.duration, seed=args.seed)
    out_dir = Path(args.out) / datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    if args.format in ("parquet", "both"):
        path = write_parquet(result, out_dir)
        print(f"Parquet written to {path}")
    if args.format in ("jsonl", "both"):
        path = write_jsonl(result, out_dir)
        print(f"JSONL written to {path}")


if __name__ == "__main__":
    main()
