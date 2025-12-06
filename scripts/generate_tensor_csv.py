#!/usr/bin/env python3
"""Generate stress/strain/shear CSV files using the Digital Knee Twin synthetic provider."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dkt import DigitalKneeTwin


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate tensor CSV via Digital Knee Twin.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", required=True, help="CSV path to write.")
    parser.add_argument("--patient-id", required=False, help="Optional patient identifier.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    twin = DigitalKneeTwin(seed=args.seed)
    result = twin.simulate(
        args.scenario,
        steps=args.steps,
        duration_s=args.duration,
        seed=args.seed,
        patient_id=args.patient_id,
    )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["time", "stress", "strain", "shear"])
        writer.writeheader()
        for frame in result.frames:
            writer.writerow(
                {"time": frame.time, "stress": frame.stress, "strain": frame.strain, "shear": frame.shear}
            )


if __name__ == "__main__":
    main()
