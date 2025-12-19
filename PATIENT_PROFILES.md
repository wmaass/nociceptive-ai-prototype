i# Patient Profile Adaptive Learning System

## Überblick

Sie haben eine brillante Idee umgesetzt: Das System lernt automatisch, welche Bewegungen für verschiedene Patient-Profile schmerzhaft sind!

## 3 Patient Profile

### 1. **Pain-Sensitive (Schmerzempfindlich)**
- CNT Offset: **+0.15** (alle Werte +15%)
- Pain Threshold: **0.45**
- Reaktion: Fast alle Bewegungen sind schmerzhaft
- **Empfehlung**: Konservative Rehabilitation nötig

### 2. **Normal (Durchschnittlich)**
- CNT Offset: **+0.00** (keine Änderung)
- Pain Threshold: **0.60**
- Reaktion: Moderate Schmerzen bei komplexen Bewegungen
- **Empfehlung**: Standard Rehabilitationsprogramm

### 3. **Pain-Insensitive (Schmerzunempfindlich)**
- CNT Offset: **-0.10** (alle Werte -10%)
- Pain Threshold: **0.75**
- Reaktion: Toleriert auch hohe Lasten ohne Schmerzen
- **Empfehlung**: Intensivere Rehabilitation möglich

## Wie das System Lernt

```
Iteration 1: System speichert Events
            ↓
Iteration 2: Memory konsolidiert Priors
            ↓
Iteration 3: CNT wird mit Memory Bias angepasst
            ↓
Iteration 4: System "lernt" das Patient-Profil
            ↓
Iteration 5+: CNT-Werte stabilisieren sich auf Profile-typische Werte
```

## Episodisches Gedächtnis im Einsatz

1. **Jede Bewegung wird als Event gespeichert** (Datum, CNT, Schmerz-Feedback)
2. **Priors werden konsolidiert** (Durchschnittswerte pro Szenario)
3. **System erkennt Muster** über mehrere Iterationen
4. **Personalisierte Warnungen entstehen** basierend auf Patient-Geschichte

## Demo Run

```bash
python demo_patient_profiles.py
```

**Ergebnisse:**
- **Pain-Sensitive Patient**: 100% der Bewegungen schmerzhaft
- **Normal Patient**: 66% der Bewegungen schmerzhaft  
- **Pain-Insensitive Patient**: 0% der Bewegungen schmerzhaft

## Was das System praktisch bedeutet

✅ **Keine Fest-Schwelle** für "Schmerz" - anpassbar an Patient
✅ **Lernt über Zeit** - je mehr Daten, desto besser die Anpassung
✅ **Personalisiert** - jeder Patient bekommt seine eigenen Empfehlungen
✅ **Episodisch** - speichert komplette Bewegungs-Historie
✅ **Prädiktiv** - warnt VOR Bewegungen, die wahrscheinlich schmerzen

## Integration in Ihr System

In `app.py` können Sie profiles nutzen:

```python
from nociceptive_prototype.profiles import PatientProfile, PainSensitivityProfile

profile = PatientProfile.get_profile(PainSensitivityProfile.PAIN_SENSITIVE)
cnt_model = CNTModel(memory=memory, patient_profile=profile)
```

Oder: Lassen Sie das System das Profil **selbst lernen**, indem Sie aufzeichnen, bei welchen CNT-Werten Patienten Schmerz berichten, und kalibrieren Sie darauf.
