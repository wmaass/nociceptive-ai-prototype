#!/usr/bin/env python3
"""
OpenSim + FEBio runner wrapper with Rosetta support.

The script accepts the standard DKT CLI arguments, executes the configured OpenSim/FEBio
commands (optionally wrapped with `arch -x86_64` on Apple Silicon), and converts the
resulting tensor CSV into the JSON schema expected by the `opensim_febio` provider.

Usage example:
    python scripts/opensim_febio_stub.py \\
        --scenario normal --steps 80 --duration 1.6 --out /tmp/output.json \\
        --config dkt/providers/opensim_pipeline.example.json

Replace the example config with your actual pipeline definitions.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dkt.config import SCENARIOS
from dkt.providers.synthetic import SyntheticProvider


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OpenSim + FEBio workflow and emit tensor JSON.")
    parser.add_argument("--scenario", required=True, help="Scenario label defined in dkt/config.py.")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--out", required=True, help="Path to write JSON output.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--patient-id", help="Patient identifier for the current run.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "dkt" / "providers" / "opensim_pipeline.example.json"),
        help="JSON config describing OpenSim/FEBio commands and output files.",
    )
    parser.add_argument(
        "--no-rosetta",
        action="store_true",
        help="Disable Rosetta wrapping even on Apple Silicon.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenario_config = load_config(Path(args.config)).get(args.scenario)
    if scenario_config is None:
        print(
            f"[opensim-runner] Scenario '{args.scenario}' missing in {args.config}; falling back to synthetic tensors.",
            file=sys.stderr,
        )
        write_fallback(args, Path(args.out))
        return
    fmt = build_format_context(args)
    run_pipeline(
        scenario_config,
        fmt=fmt,
        steps=args.steps,
        duration=args.duration,
        seed=args.seed,
        use_rosetta=should_use_rosetta(args.no_rosetta),
    )
    csv_path = Path(format_token(scenario_config["tensor_csv"], fmt))
    if not csv_path.exists():
        print(
            f"[opensim-runner] tensor_csv '{csv_path}' not found; falling back to synthetic tensors.",
            file=sys.stderr,
        )
        write_fallback(args, Path(args.out))
        return
    frames = parse_tensor_csv(csv_path)
    context = scenario_config.get("context", {})
    context = {
        **context,
        "provider": "opensim_febio",
        "tensor_source": str(csv_path),
        "patient_id": args.patient_id,
    }
    payload = {"context": context, "frames": frames}
    Path(args.out).write_text(json.dumps(payload), encoding="utf-8")


def load_config(path: Path) -> Dict[str, Dict]:
    if not path.exists():
        print(f"[opensim-runner] Config '{path}' not found.", file=sys.stderr)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_format_context(args: argparse.Namespace) -> Dict[str, str | int | float | None]:
    return {
        "scenario": args.scenario,
        "steps": args.steps,
        "duration": args.duration,
        "seed": args.seed if args.seed is not None else "",
        "patient_id": args.patient_id or "",
        "repo_root": str(PROJECT_ROOT),
        "opensim_cmd": os.environ.get("OPENSIM_CMD", "/Applications/OpenSim 4.5/bin/opensim-cmd"),
        "febio_cmd": os.environ.get("FEBIO_CMD", "/Applications/FEBioStudio/bin/febio4"),
        "work_dir": str(Path.cwd()),
        "python": sys.executable,
    }


def should_use_rosetta(disable_flag: bool) -> bool:
    if disable_flag:
        return False
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def run_pipeline(
    scenario_cfg: Dict,
    *,
    fmt: Dict,
    steps: int,
    duration: float,
    seed: int | None,
    use_rosetta: bool,
) -> None:
    env = os.environ.copy()
    env["DKT_STEPS"] = str(steps)
    env["DKT_DURATION"] = str(duration)
    if seed is not None:
        env["DKT_SEED"] = str(seed)
    if fmt.get("patient_id"):
        env["DKT_PATIENT_ID"] = str(fmt["patient_id"])

    for stage in ("opensim", "febio"):
        if stage not in scenario_cfg:
            continue
        stage_cfg = scenario_cfg[stage]
        if isinstance(stage_cfg, dict):
            tokens = stage_cfg.get("command", [])
            stage_rosetta = stage_cfg.get("rosetta", True)
        else:
            tokens = stage_cfg
            stage_rosetta = True
        command = [format_token(token, fmt) for token in tokens]
        command = wrap_rosetta(command, use_rosetta and stage_rosetta)
        print(f"[opensim-runner] Running {' '.join(command)}", file=sys.stderr)
        subprocess.run(command, check=True, env=env)


def wrap_rosetta(command: List[str], enabled: bool) -> List[str]:
    if not enabled:
        return command
    return ["arch", "-x86_64", *command]


def format_token(value, fmt: Dict):
    if isinstance(value, str):
        return value.format(**fmt)
    return value


def parse_tensor_csv(path: Path) -> List[Dict[str, float]]:
    frames: List[Dict[str, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            frames.append(
                {
                    "time": float(row["time"]),
                    "stress": float(row["stress"]),
                    "strain": float(row["strain"]),
                    "shear": float(row["shear"]),
                }
            )
    return frames


def write_fallback(args: argparse.Namespace, out_path: Path) -> None:
    if args.scenario not in SCENARIOS:
        raise SystemExit(f"Unknown scenario '{args.scenario}'.")
    provider = SyntheticProvider(seed=args.seed)
    result = provider.generate(
        SCENARIOS[args.scenario],
        steps=args.steps,
        duration_s=args.duration,
        seed=args.seed,
    )
    payload = {
        "context": {
            **(result.context or {}),
            "provider": "synthetic-fallback",
            "patient_id": args.patient_id,
        },
        "frames": [
            {"time": frame.time, "stress": frame.stress, "strain": frame.strain, "shear": frame.shear}
            for frame in result.frames
        ],
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
