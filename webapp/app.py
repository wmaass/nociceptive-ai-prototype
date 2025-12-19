"""
AI Nociceptor Web Application

FastAPI backend for the nociceptor web app with real-time simulation,
visualization, and analysis capabilities.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dkt.config import ScenarioConfig, SCENARIOS
from dkt.providers import resolve_provider
from dkt.simulator import DigitalKneeTwin
from nociceptive_prototype.nfm.spatial_nociceptors import (
    KneeNociceptorSystem,
    KNEE_STRUCTURE_CONFIGS,
    SyntheticStressGenerator,
)
from nociceptive_prototype.nfm.cnt_model import CNTModel
from nociceptive_prototype.nfm.phase_model import PhaseDetector
from nociceptive_prototype.amm.memory import EpisodicMemory

# Initialize FastAPI app
app = FastAPI(
    title="AI Nociceptor Web App",
    description="Real-time nociceptor simulation and visualization",
    version="1.0.0"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
nociceptor_system = KneeNociceptorSystem()
cnt_model = CNTModel(memory=EpisodicMemory(data_dir=Path("nociceptive_prototype/data")))
phase_detector = PhaseDetector()
provider = resolve_provider("opensim_nociceptor", data_dir="data")
twin = DigitalKneeTwin(provider=provider)


# ============================================================================
# Request/Response Models
# ============================================================================

class SimulationRequest(BaseModel):
    scenario: str = "normal"
    steps: int = 100
    duration_s: float = 1.0
    patient_id: Optional[str] = None


class NociceptorActivationRequest(BaseModel):
    structure: str
    stress_field: List[List[float]]


class ScenarioInfo(BaseModel):
    name: str
    description: str
    load_factor: float
    instability: float


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web app."""
    html_path = Path(__file__).parent / "static" / "index.html"
    if html_path.exists():
        return html_path.read_text(encoding='utf-8')
    return HTMLResponse(
        content="<h1>AI Nociceptor Web App</h1><p>Frontend not found. Please check static/index.html</p>",
        status_code=404
    )


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "nociceptors": nociceptor_system.total_nociceptors,
        "structures": len(KNEE_STRUCTURE_CONFIGS)
    }


@app.get("/api/scenarios")
async def list_scenarios():
    """List available simulation scenarios."""
    scenarios = []
    for key, config in SCENARIOS.items():
        scenarios.append({
            "id": key,
            "name": config.name,
            "description": getattr(config, 'description', ''),
            "load_factor": config.load_factor,
            "instability": config.instability,
        })
    return scenarios


@app.get("/api/structures")
async def list_structures():
    """List all nociceptor structures."""
    structures = []
    for key, config in KNEE_STRUCTURE_CONFIGS.items():
        structures.append({
            "id": key,
            "name": config.name,
            "grid_shape": config.grid_shape,
            "innervation_density": config.innervation_density,
            "weight_in_cnt": config.weight_in_cnt,
            "threshold_range": config.threshold_range,
            "description": config.description,
        })
    return structures


@app.post("/api/simulate")
async def run_simulation(request: SimulationRequest):
    """Run a nociceptor simulation."""
    try:
        # Get scenario config
        if request.scenario not in SCENARIOS:
            raise HTTPException(status_code=404, detail=f"Scenario '{request.scenario}' not found")
        
        scenario_config = SCENARIOS[request.scenario]
        
        # Run simulation
        try:
            result = twin.simulate(
                request.scenario,
                steps=request.steps,
                duration_s=request.duration_s,
                patient_id=request.patient_id,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Simulation failed: {str(e)}")
        
        if not result or not result.frames:
            raise HTTPException(status_code=500, detail="Simulation returned no frames")
        
        # Process through nociceptor system
        nociceptor_results = []
        cnt_sequence = []
        phases = []
        
        # Generate stress fields based on scenario
        generator = SyntheticStressGenerator()
        
        # Map scenario to stress generation method
        scenario_methods = {
            'normal': generator.generate_normal,
            'acl_deficient': generator.generate_acl_injury,
            'meniscus_overload': generator.generate_meniscus_overload,
            'capsule_overload': lambda: generator.generate_overload('capsule'),
            'fat_pad_overload': lambda: generator.generate_overload('fat_pad'),
        }
        
        generate_stress = scenario_methods.get(
            request.scenario,
            generator.generate_normal
        )
        
        for i, frame in enumerate(result.frames):
            try:
                # Generate stress fields for this frame
                stress_fields = generate_stress()
                
                # Process through nociceptor system
                nociceptor_result = nociceptor_system.process(stress_fields)
                
                # Compute CNT
                from dkt.models import SimulationResult
                sim_result = SimulationResult(
                    scenario=request.scenario,
                    patient_id=request.patient_id or "default",
                    context={},
                    frames=[frame],
                )
                cnt_event = cnt_model.evaluate(sim_result)
                
                # Extract structure activations safely
                # nociceptor_result structure: {'structures': {...}, 'cnt': float, 'dominant_source': str, ...}
                structure_activations = {}
                if isinstance(nociceptor_result, dict) and 'structures' in nociceptor_result:
                    for struct_name, struct_data in nociceptor_result['structures'].items():
                        if isinstance(struct_data, dict):
                            structure_activations[struct_name] = {
                                "mean_activation": float(struct_data.get("mean", 0.0)),
                                "max_activation": float(struct_data.get("max", 0.0)),
                                "cnt_contribution": float(struct_data.get("mean", 0.0) * nociceptor_system.configs[struct_name].weight_in_cnt if struct_name in nociceptor_system.configs else 0.0),
                            }
                
                # Get total CNT from nociceptor system or CNT model
                total_cnt = float(nociceptor_result.get("cnt", cnt_event.cnt)) if isinstance(nociceptor_result, dict) else float(cnt_event.cnt)
                
                # Store results
                nociceptor_results.append({
                    "timestamp": float(frame.time),
                    "structure_activations": structure_activations,
                    "total_cnt": total_cnt,
                })
                
                cnt_sequence.append(float(cnt_event.cnt))
            except Exception as e:
                # Log error but continue with other frames
                print(f"Error processing frame {i}: {e}")
                continue
        
        if not cnt_sequence:
            raise HTTPException(status_code=500, detail="No valid CNT values computed")
        
        # Detect phases
        if len(cnt_sequence) > 1:
            try:
                times = [r["timestamp"] for r in nociceptor_results]
                detected_phases = phase_detector.detect_phases(
                    np.array(cnt_sequence),
                    np.array(times)
                )
                phases = [
                    {
                        "phase": p.phase.name,
                        "start_time": float(p.start_time),
                        "end_time": float(p.end_time),
                        "mean_cnt": float(p.mean_cnt),
                    }
                    for p in detected_phases
                ]
            except Exception as e:
                print(f"Phase detection failed: {e}")
                phases = []
        
        return {
            "scenario": request.scenario,
            "steps": request.steps,
            "duration_s": request.duration_s,
            "nociceptor_results": nociceptor_results,
            "cnt_sequence": cnt_sequence,
            "phases": phases,
            "summary": {
                "mean_cnt": float(np.mean(cnt_sequence)),
                "max_cnt": float(np.max(cnt_sequence)),
                "min_cnt": float(np.min(cnt_sequence)),
                "n_phases": len(phases),
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_detail = f"{str(e)}\n{traceback.format_exc()}"
        print(f"Simulation error: {error_detail}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/api/nociceptor/activate")
async def activate_nociceptor(request: NociceptorActivationRequest):
    """Process a stress field through a specific nociceptor structure."""
    try:
        if request.structure not in KNEE_STRUCTURE_CONFIGS:
            raise HTTPException(
                status_code=404,
                detail=f"Structure '{request.structure}' not found"
            )
        
        # Convert to numpy array
        stress_array = np.array(request.stress_field)
        
        # Get the grid for this structure
        grid = nociceptor_system.grids.get(request.structure)
        if grid is None:
            raise HTTPException(
                status_code=500,
                detail=f"Grid not initialized for structure '{request.structure}'"
            )
        
        # Process
        if len(stress_array.shape) == 2:
            result = grid.process(stress_array)
        elif len(stress_array.shape) == 3:
            result = grid.process(stress_array)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid stress field shape: {stress_array.shape}"
            )
        
        return {
            "structure": request.structure,
            "mean_activation": float(result.get("mean_activation", 0.0)),
            "max_activation": float(result.get("max_activation", 0.0)),
            "cnt_contribution": float(result.get("cnt_contribution", 0.0)),
            "n_activated": int(result.get("n_activated", 0)),
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/nociceptor/structure/{structure_id}")
async def get_structure_info(structure_id: str):
    """Get detailed information about a nociceptor structure."""
    if structure_id not in KNEE_STRUCTURE_CONFIGS:
        raise HTTPException(status_code=404, detail="Structure not found")
    
    config = KNEE_STRUCTURE_CONFIGS[structure_id]
    grid = nociceptor_system.grids.get(structure_id)
    
    return {
        "id": structure_id,
        "name": config.name,
        "grid_shape": config.grid_shape,
        "n_nociceptors": grid.n_nociceptors if grid else 0,
        "innervation_density": config.innervation_density,
        "threshold_range": config.threshold_range,
        "sensitivity_range": config.sensitivity_range,
        "weight_in_cnt": config.weight_in_cnt,
        "description": config.description,
    }


@app.get("/api/visualization/knee")
async def get_knee_visualization_data():
    """Get data for knee nociceptor location visualization."""
    structures = []
    for key, config in KNEE_STRUCTURE_CONFIGS.items():
        grid = nociceptor_system.grids.get(key)
        structures.append({
            "id": key,
            "name": config.name,
            "color": _get_structure_color(key),
            "innervation_density": config.innervation_density,
            "location": _get_structure_location(key),
            "grid_shape": config.grid_shape,
            "n_nociceptors": grid.n_nociceptors if grid else 0,
            "weight_in_cnt": config.weight_in_cnt,
            "threshold_range": config.threshold_range,
        })
    return {"structures": structures}


@app.get("/api/visualization/lifetime")
async def get_lifetime_progression():
    """Get lifetime pain progression data for brick layer."""
    lifetime_data_path = project_root / "data" / "lifetime_simulation.json"
    
    if not lifetime_data_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Lifetime simulation data not found. Run scripts/simulate_lifetime_pain.py first."
        )
    
    try:
        with open(lifetime_data_path, 'r') as f:
            data = json.load(f)
        
        # Extract data for visualization
        ages = [d['age'] for d in data]
        mean_cnts = [d['mean_cnt'] for d in data]
        max_cnts = [d['max_cnt'] for d in data]
        min_cnts = [d['min_cnt'] for d in data]
        std_cnts = [d.get('std_cnt', 0.0) for d in data]
        phases = [d['dominant_phase'] for d in data]
        
        # Compute confidence intervals
        confidence_68_upper = [m + s for m, s in zip(mean_cnts, std_cnts)]
        confidence_68_lower = [m - s for m, s in zip(mean_cnts, std_cnts)]
        confidence_95_upper = [m + 2*s for m, s in zip(mean_cnts, std_cnts)]
        confidence_95_lower = [m - 2*s for m, s in zip(mean_cnts, std_cnts)]
        
        # Clip to valid range
        confidence_68_upper = [min(1.0, max(0.0, v)) for v in confidence_68_upper]
        confidence_68_lower = [min(1.0, max(0.0, v)) for v in confidence_68_lower]
        confidence_95_upper = [min(1.0, max(0.0, v)) for v in confidence_95_upper]
        confidence_95_lower = [min(1.0, max(0.0, v)) for v in confidence_95_lower]
        
        # Find knee replacement threshold crossing (CNT = 0.720)
        KNEE_REPLACEMENT_THRESHOLD = 0.720
        replacement_age = None
        for i, cnt in enumerate(mean_cnts):
            if cnt >= KNEE_REPLACEMENT_THRESHOLD:
                replacement_age = ages[i]
                break
        
        return {
            "ages": ages,
            "mean_cnts": mean_cnts,
            "max_cnts": max_cnts,
            "min_cnts": min_cnts,
            "std_cnts": std_cnts,
            "phases": phases,
            "confidence_68_upper": confidence_68_upper,
            "confidence_68_lower": confidence_68_lower,
            "confidence_95_upper": confidence_95_upper,
            "confidence_95_lower": confidence_95_lower,
            "knee_replacement_threshold": KNEE_REPLACEMENT_THRESHOLD,
            "knee_replacement_age": replacement_age,
            "summary": {
                "total_increase": float(mean_cnts[-1] - mean_cnts[0]),
                "peak_cnt": float(max(max_cnts)),
                "years_worked": data[-1].get('years_worked', 0),
                "final_phase": phases[-1],
                "avg_uncertainty": float(np.mean(std_cnts)),
                "max_uncertainty": float(np.max(std_cnts)),
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading lifetime data: {str(e)}")


def _get_structure_color(structure_id: str) -> str:
    """Get color for structure visualization."""
    color_map = {
        "capsule": "#FF0000",  # Red
        "fat_pad": "#FFA500",  # Orange
        "acl": "#0000FF",      # Blue
        "pcl": "#00FF00",      # Green
        "mcl": "#FF00FF",      # Magenta
        "lcl": "#FFD700",      # Gold
        "subchondral_medial": "#800080",  # Purple
        "subchondral_lateral": "#800080",  # Purple
        "periosteum_femur": "#00FFFF",  # Cyan
        "periosteum_tibia": "#00FFFF",  # Cyan
    }
    return color_map.get(structure_id, "#808080")


def _get_structure_location(structure_id: str) -> str:
    """Get anatomical location description."""
    location_map = {
        "capsule": "Wrapping around entire joint",
        "fat_pad": "Behind patella (Hoffa's fat pad)",
        "acl": "Anterior cruciate ligament",
        "pcl": "Posterior cruciate ligament",
        "mcl": "Medial collateral ligament",
        "lcl": "Lateral collateral ligament",
        "subchondral_medial": "Medial tibial plateau",
        "subchondral_lateral": "Lateral tibial plateau",
        "periosteum_femur": "Femur bone surface",
        "periosteum_tibia": "Tibia bone surface",
    }
    return location_map.get(structure_id, "Unknown location")


# Mount static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Add error handler for 404
@app.exception_handler(404)
async def not_found_handler(request, exc):
    if request.url.path.startswith("/api/"):
        return JSONResponse(
            status_code=404,
            content={"detail": f"API endpoint not found: {request.url.path}"}
        )
    return JSONResponse(
        status_code=404,
        content={"detail": "Resource not found"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

