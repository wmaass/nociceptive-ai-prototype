#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dkt import PatientRegistry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage patient registry for the Digital Knee Twin.")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("list", help="List all registered patients.")

    show_parser = subparsers.add_parser("show", help="Show metadata for a patient.")
    show_parser.add_argument("patient_id")

    config_parser = subparsers.add_parser("config", help="Show knee twin config for a patient.")
    config_parser.add_argument("patient_id")

    export_parser = subparsers.add_parser("export", help="Export registry to JSON.")
    export_parser.add_argument("--out", default="patients_export.json")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = PatientRegistry()
    if args.command == "list":
        for patient in registry.list_patients():
            print(f"{patient.patient_id:10}  {patient.alias:15}  sex={patient.sex or '-'} age={patient.age or '-'}")
        return
    if args.command == "show":
        patient = registry.get_patient(args.patient_id)
        if not patient:
            raise SystemExit(f"Patient '{args.patient_id}' not found.")
        print(json.dumps(patient.__dict__, indent=2))
        return
    if args.command == "config":
        config = registry.get_config(args.patient_id)
        if not config:
            raise SystemExit(f"No KneeTwinConfig for '{args.patient_id}'.")
        print(json.dumps(config.__dict__, indent=2))
        return
    if args.command == "export":
        out_path = Path(args.out)
        out_path.write_text(json.dumps(registry.to_dict(), indent=2), encoding="utf-8")
        print(f"Registry exported to {out_path}")
        return
    print("No command provided. Use -h for help.")


if __name__ == "__main__":
    main()
