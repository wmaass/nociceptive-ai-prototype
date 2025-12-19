# AI Nociceptor Web App

A modern web application for real-time nociceptor simulation and visualization.

## Features

- **Real-time Simulation**: Run nociceptor simulations with configurable scenarios
- **Interactive Visualizations**: CNT timeseries charts and phase detection
- **Structure Information**: View all nociceptor structures and their properties
- **RESTful API**: Complete FastAPI backend for programmatic access

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or install web app specific dependencies
pip install fastapi uvicorn[standard] pydantic
```

## Running the Web App

```bash
# From the project root
cd webapp
python app.py

# Or using uvicorn directly
uvicorn webapp.app:app --host 0.0.0.0 --port 8000 --reload
```

Then open your browser to: `http://localhost:8000`

## API Endpoints

### Health Check
- `GET /api/health` - Check API health and nociceptor system status

### Scenarios
- `GET /api/scenarios` - List all available simulation scenarios

### Structures
- `GET /api/structures` - List all nociceptor structures
- `GET /api/nociceptor/structure/{structure_id}` - Get detailed structure info

### Simulation
- `POST /api/simulate` - Run a nociceptor simulation
  ```json
  {
    "scenario": "normal",
    "steps": 100,
    "duration_s": 1.0,
    "patient_id": null
  }
  ```

### Nociceptor Activation
- `POST /api/nociceptor/activate` - Process a stress field through a structure

## Frontend

The frontend is a single-page application located in `webapp/static/index.html`. It includes:

- Simulation controls
- Real-time CNT visualization
- Phase detection charts
- Structure information display
- Summary statistics

## Development

To develop the web app:

1. Make changes to `webapp/app.py` for backend changes
2. Make changes to `webapp/static/index.html` for frontend changes
3. The app will auto-reload with `--reload` flag

## Architecture

- **Backend**: FastAPI with async support
- **Frontend**: Vanilla JavaScript with Chart.js for visualizations
- **Nociceptor System**: Integrated with existing `KneeNociceptorSystem`
- **CNT Model**: Uses `CNTModel` for computational nociceptive trace computation
- **Phase Detection**: Integrated `PhaseDetector` for pain phase analysis

