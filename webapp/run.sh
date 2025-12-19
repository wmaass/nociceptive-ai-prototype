#!/bin/bash
# Run the AI Nociceptor Web App

cd "$(dirname "$0")/.."

# Activate conda environment if available
if command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook)"
    conda activate opensim-env 2>/dev/null || echo "Conda environment not found, using system Python"
fi

# Run the web app
python -m uvicorn webapp.app:app --host 0.0.0.0 --port 8000 --reload

