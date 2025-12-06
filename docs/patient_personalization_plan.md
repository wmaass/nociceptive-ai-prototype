# Patient-Personalisierung – Umsetzungsplan

Dieser Plan beschreibt, wie der bestehende Nociceptive-AI-Prototyp von einem generischen Knie-Modell auf patientenspezifische Digital Twins erweitert wird. Er ist in klar abgegrenzte Phasen und umsetzbare Tickets strukturiert.

---

## Zielbild
- Jede Simulation, jeder CNT-Event und jede AMM-Episode ist eindeutig einem `patient_id` zugeordnet.
- Das Dashboard bietet eine Patientenauswahl und zeigt ausschließlich patientenspezifische Daten.
- Twin-Konfigurationen (OpenSim/FEBio-Dateien) sind pro Patient versioniert.

---

## Phase 1 – Daten- & Modellbasis personalisieren

### 1.1 Datenmodell erweitern
- **Neue Entitäten**
  - `Patient`: `patient_id` (UUID), `alias`, optionale Meta-Infos (Geschlecht, Alter…).
  - `KneeTwinConfig`: `patient_id`, Pfade zu OpenSim/FEBio/MRT-Assets (`opensim_model_path`, `fe_mesh_path`, …), Parametertuning (ROM, Steifigkeit).
- **Tickets**
  1. Schema/Dataclass für `Patient` & `KneeTwinConfig` definieren (Python + JSON/DB).
  2. Management-CLI (`scripts/patient_admin.py`) zum Anlegen/Listen von Patienten.

### 1.2 Simulation patientenspezifisch machen
- `DigitalKneeTwin.simulate()` → Signatur `simulate(patient_id, scenario, …)`.
- Loader zieht die passende `KneeTwinConfig`, lädt patientenspezifische OpenSim/FEBio-Dateien, optional Fallback auf generische Assets.
- **Tickets**
  3. Provider-Registry um `patient_id` ergänzen (synthetic + opensim_febio + future FE).
  4. Config-Dateien `configs/patients/<id>.yaml` einführen (Paths + Szenario-Defaults).

---

## Phase 2 – CNT & AMM patientenspezifisch

### 2.1 CNT-Events mit `patient_id`
- JSONL/DB-Eintrag erweitert um: `patient_id`, `episode_id`, `timestamp`, `context`.
- `amm/memory.py` liest & schreibt patientenspezifisch (z. B. `data/cnt_events/<patient_id>.jsonl` oder DB-Table).
- **Tickets**
  5. CNTEvent-Dataclass aktualisieren.
  6. Speicherpfade/Tabellen partitionieren (`cnt_events_{patient_id}.jsonl` oder DB).

### 2.2 AMM / Priors segmentieren
- Konsolidierung erfolgt mit `WHERE patient_id = ?`.
- REST-API (oder CLI) liefert Priors nur für den aktiven Patienten.
- **Tickets**
  7. `EpisodicMemory.consolidate(patient_id)` hinzufügen.
  8. REST-/CLI-Endpunkte aktualisieren (z. B. `python -m nociceptive_prototype.cli priors --patient PAT-001`).

---

## Phase 3 – API & Sicherheit

### 3.1 API-Routen
- Neue Routenstruktur:
  - `GET /patients`
  - `GET /patients/{patient_id}/cnt/timeline`
  - `GET /patients/{patient_id}/cnt/priors`
  - `GET /patients/{patient_id}/cnt/events?limit=50`
- **Tickets**
  9. Leichtgewichtige FastAPI/Flask-API oder Erweiterung des bestehenden Dashboards (falls CLI only – analog implementieren).

### 3.2 Pseudonymisierung
- `patient_id` als Pseudonym (`PAT-001`), Mapping zu Real-ID außerhalb des Systems.
- Richtlinie + Utility (`docs/pseudonym_guidelines.md`).
- **Tickets**
  10. Dokumentation & Validierung, dass Klartext-IDs nicht geloggt werden.

---

## Phase 4 – Dashboard/UI

### 4.1 Patientenselektion
- Dropdown/Suchfeld (z. B. im bestehenden HTML-UI oder geplanter Dash-App).
- OnChange lädt patientenspezifische Endpunkte.
- **Tickets**
  11. UI-Server (`dashboard/ui_server.py`) erweitern: `/api/patients`, `/api/patients/{id}/events`.
  12. Frontend (index.html): Dropdown + `fetch(/api/patients/${id}/…)`.

### 4.2 Visualisierungen
- CNT-Timeline zeigt Sessions einer Person.
- Priors-Tabelle pro Szenario.
- Eventliste nur für aktiven Patienten.
- **Tickets**
  13. Chart.js-Update: Farben nach Szenario, Achse = Episode/Timestamp.
  14. Priors-Renderer filtert per Patient.

---

## Phase 5 – Personalisierte Twin-Assets (optional)

### 5.1 Image-to-Twin Workflow
- Pipeline dokumentieren: MRI/CT → Segmentierung → Mesh → FEBio/OpenSim.
- Stored under `assets/opensim/<patient_id>/…`.
- **Tickets**
  15. README + Skriptvorlage (`scripts/import_patient_assets.py`).

### 5.2 Ganganalyse/Wearables
- Import von Motion-Capture-/IMU-Daten (CSV/JSON) → Szenarioparameter.
- **Tickets**
  16. Parser + Mappings (z. B. `data/mocap/<patient_id>/<session>.csv`).

---

## Phase 6 – UX & Kommunikation
- UI-Labels: „Patient: KneeTwin-01“ + Datum.
- Tooltips erklären CNT.
- Optional: Normbereich vs. Patient overlay.
- **Tickets**
  17. UI-Textmodule + Doku `docs/ui_care_guidelines.md`.

---

## Sprint-Vorschlag (Beispiel, 2-Wochen-Sprints)

### Sprint A
1. Patient/KneeTwinConfig Datenmodell (Tickets 1–4)
2. CNT-Event Speicherung (Ticket 5)

### Sprint B
3. AMM/Prior Segmentierung (Tickets 6–8)
4. API-Routen (Ticket 9)

### Sprint C
5. Frontend + Patientenselektion (Tickets 11–14)
6. Doku & Pseudonymisierung (Tickets 10, 17)

### Sprint D (optional)
7. Asset-Import & Ganganalyse (Tickets 15–16)

---

## Nächste Schritte
1. **Ticket-Backlog anlegen** (siehe Nummerierung).
2. **Patienten-Dummy-Daten erstellen** (`data/patients.json`).
3. **Developer Onboarding**: README auf neue Befehle aktualisieren.

> Sobald reale OpenSim/FEBio-Assets vorliegen, kann `opensim_pipeline.local.json` pro Patient gefüllt werden. Bis dahin weiter mit dem synthetischen Provider arbeiten.
