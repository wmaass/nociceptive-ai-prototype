from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from dkt import PatientRegistry
from nociceptive_prototype.amm.memory import EpisodicMemory

app = FastAPI(title="Nociceptive AI API", version="0.1.0")
registry = PatientRegistry()
memory = EpisodicMemory(data_dir=Path("nociceptive_prototype/data"))


@app.get("/patients")
def list_patients():
    return [
        {"patient_id": patient.patient_id, "alias": patient.alias, "sex": patient.sex, "age": patient.age}
        for patient in registry.list_patients()
    ]


@app.get("/patients/{patient_id}")
def get_patient(patient_id: str):
    patient = registry.get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    config = registry.get_config(patient_id)
    return {"patient": patient.__dict__, "config": config.__dict__ if config else None}


@app.get("/patients/{patient_id}/cnt/events")
def get_events(patient_id: str, limit: int = Query(20, ge=1, le=100)):
    events = memory.recent_events(patient_id=patient_id, limit=limit)
    return events


@app.get("/patients/{patient_id}/cnt/priors")
def get_priors(patient_id: str):
    priors = memory.load_priors(patient_id=patient_id)
    return [prior.__dict__ for prior in priors]


@app.get("/patients/{patient_id}/cnt/timeline")
def get_timeline(patient_id: str):
    events = memory.recent_events(patient_id=patient_id, limit=100)
    timeline = [
        {"scenario": event["scenario"], "cnt": event["cnt"], "timestamp": event.get("timestamp")}
        for event in events
    ]
    return timeline
