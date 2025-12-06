from __future__ import annotations

import argparse
import json
from pathlib import Path

from dkt import PatientRegistry
from nociceptive_prototype.amm.memory import EpisodicMemory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CLI utilities for the Nociceptive AI prototype.")
    subparsers = parser.add_subparsers(dest="command")

    # patients
    subparsers.add_parser("patients", help="List registered patients.")

    show_parser = subparsers.add_parser("patient", help="Show patient metadata.")
    show_parser.add_argument("patient_id")

    # CNT events / priors
    priors_parser = subparsers.add_parser("priors", help="Show nociceptive priors for a patient.")
    priors_parser.add_argument("patient_id")
    priors_parser.add_argument(
        "--data-dir",
        default="nociceptive_prototype/data",
        help="Directory containing per-patient CNT logs.",
    )

    events_parser = subparsers.add_parser("events", help="Show recent CNT events for a patient.")
    events_parser.add_argument("patient_id")
    events_parser.add_argument(
        "--data-dir",
        default="nociceptive_prototype/data",
        help="Directory containing per-patient CNT logs.",
    )
    events_parser.add_argument("--limit", type=int, default=5)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = PatientRegistry()
    if args.command == "patients":
        for patient in registry.list_patients():
            print(f"{patient.patient_id:10}  {patient.alias:15}  sex={patient.sex or '-'} age={patient.age or '-'}")
        return
    if args.command == "patient":
        patient = registry.get_patient(args.patient_id)
        if not patient:
            raise SystemExit(f"Patient '{args.patient_id}' not found.")
        print(json.dumps(patient.__dict__, indent=2))
        return
    if args.command in ("priors", "events"):
        data_dir = Path(args.data_dir)
        memory = EpisodicMemory(data_dir=data_dir)
        if args.command == "priors":
            priors = memory.load_priors(patient_id=args.patient_id)
            print(json.dumps([prior.__dict__ for prior in priors], indent=2))
        else:
            events = memory.recent_events(patient_id=args.patient_id, limit=args.limit)
            print(json.dumps(events, indent=2))
        return
    raise SystemExit("Unknown command. Use --help for options.")


if __name__ == "__main__":
    main()
