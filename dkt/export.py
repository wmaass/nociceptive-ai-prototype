from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional dependency
    pd = None

from dkt.simulator import SimulationResult


def _rows(result: SimulationResult):
    for frame in result.frames:
        yield {
            "time": frame.time,
            "stress": frame.stress,
            "strain": frame.strain,
            "shear": frame.shear,
            "scenario": result.scenario,
            "patient_id": result.patient_id,
            "load_factor": result.context["load_factor"],
            "instability_index": result.context["instability_index"],
        }


def result_to_dataframe(result: SimulationResult):
    if pd is None:
        raise RuntimeError("pandas is required to build a DataFrame. Install pandas to export Parquet.")
    return pd.DataFrame(list(_rows(result)))


def write_parquet(result: SimulationResult, out_dir: Path, filename: Optional[str] = None) -> Path:
    if pd is None:
        raise RuntimeError("pandas is required to export Parquet datasets. Run `pip install pandas pyarrow`.")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = result_to_dataframe(result)
    name = filename or f"{result.scenario}_{len(result.frames)}steps.parquet"
    path = out_dir / name
    df.to_parquet(path, index=False)
    return path


def write_jsonl(result: SimulationResult, out_dir: Path, filename: Optional[str] = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = filename or f"{result.scenario}_{len(result.frames)}steps.jsonl"
    path = out_dir / name
    with path.open("w", encoding="utf-8") as fh:
        for payload in _rows(result):
            fh.write(json.dumps(payload) + "\n")
    return path
