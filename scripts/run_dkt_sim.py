#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dkt import DigitalKneeTwin
from dkt.export import write_jsonl, write_parquet
from dkt.patient_registry import PatientRegistry
from dkt.providers import resolve_provider


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate batch Digital Knee Twin simulations.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["normal", "acl_deficient", "meniscus_overload"],
        help="Scenarios to simulate.",
    )
    parser.add_argument("--repeats", type=int, default=3, help="How many runs per scenario.")
    parser.add_argument("--out", default="data/dkt_samples", help="Directory for dataset outputs.")
    parser.add_argument("--seed", type=int, default=1234, help="Base random seed.")
    parser.add_argument(
        "--format",
        choices=["parquet", "jsonl", "both"],
        default="jsonl",
        help="Dataset format (default jsonl to avoid optional deps).",
    )
    parser.add_argument(
        "--provider",
        choices=["synthetic", "opensim_febio"],
        default="synthetic",
        help="Which DKT provider to use.",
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
    parser.add_argument(
        "--patient-ids",
        nargs="+",
        help="Explicit list of patient IDs to simulate; overrides automatic assignment.",
    )
    parser.add_argument(
        "--patient-map",
        help="Path to JSON mapping of scenario -> patient_id.",
    )
    parser.add_argument(
        "--batch-file",
        help="JSON file describing multiple simulation jobs (e.g. [{'patient_id': 'PAT-001', 'scenarios': ['normal'], 'repeats': 3}]).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    provider_kwargs = {}
    if args.provider == "opensim_febio":
        if args.opensim_runner:
            provider_kwargs["runner"] = args.opensim_runner
        if args.opensim_config:
            provider_kwargs["pipeline_config"] = args.opensim_config
    provider = resolve_provider(args.provider, **provider_kwargs)
    twin = DigitalKneeTwin(provider=provider)

    if args.batch_file:
        batch = _load_batch_file(args.batch_file)
        offset = 0
        for job in batch:
            job_scenarios = job.get("scenarios") or args.scenarios
            job_repeats = job.get("repeats", args.repeats)
            job_patient = job.get("patient_id")
            print(f"Running batch job for patient={job_patient or 'auto'} scenarios={job_scenarios} repeats={job_repeats}")
            mapping = {scenario: job_patient for scenario in job_scenarios}
            _run_scenarios(args, twin, job_scenarios, job_repeats, mapping, out_dir, offset=offset)
            offset += len(job_scenarios)
    else:
        scenario_patients = _load_patient_mapping(args)
        _run_scenarios(args, twin, args.scenarios, args.repeats, scenario_patients, out_dir)


def _load_patient_mapping(args: argparse.Namespace) -> Dict[str, str | None]:
    if args.patient_map:
        mapping_path = Path(args.patient_map)
        if not mapping_path.exists():
            raise SystemExit(f"Patient map file '{mapping_path}' not found.")
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        return data
    if args.patient_ids:
        ids = args.patient_ids
        return {scenario: ids[idx % len(ids)] for idx, scenario in enumerate(args.scenarios)}
    registry = PatientRegistry()
    patients = registry.list_patients()
    if not patients:
        return {scenario: None for scenario in args.scenarios}
    return {scenario: patients[idx % len(patients)].patient_id for idx, scenario in enumerate(args.scenarios)}


def _load_batch_file(path: str) -> List[Dict]:
    batch_path = Path(path)
    if not batch_path.exists():
        raise SystemExit(f"Batch file '{batch_path}' not found.")
    data = json.loads(batch_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit("Batch file must be a JSON array.")
    return data


def _run_scenarios(
    args: argparse.Namespace,
    twin: DigitalKneeTwin,
    scenarios: List[str],
    repeats: int,
    scenario_patients: Dict[str, str | None],
    out_dir: Path,
    *,
    offset: int = 0,
) -> None:
    for idx, scenario in enumerate(scenarios):
        for run in range(repeats):
            run_seed = args.seed + (offset + idx) * 100 + run
            patient_id = scenario_patients.get(scenario)
            result = twin.simulate(scenario, seed=run_seed, patient_id=patient_id)
            scenario_dir = out_dir / scenario
            filename = f"{scenario}_run{run+1}_steps{len(result.frames)}"
            if args.format in ("parquet", "both"):
                path = write_parquet(result, scenario_dir, filename=f"{filename}.parquet")
                print(f"[{scenario}] run {run+1} (patient={patient_id or 'none'}) → {path}")
            if args.format in ("jsonl", "both"):
                path = write_jsonl(result, scenario_dir, filename=f"{filename}.jsonl")
                print(f"[{scenario}] run {run+1} (patient={patient_id or 'none'}) → {path}")


if __name__ == "__main__":
    main()
