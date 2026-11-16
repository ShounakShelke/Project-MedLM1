#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "=========================================================="
echo " Starting MedLM-1 Release 1.0.4 Clinical AI Doctor Assistant"
echo "=========================================================="
echo " Doctor Assistant Web UI: http://127.0.0.1:8000"
echo " API Documentation:       http://127.0.0.1:8000/docs"
echo " Health Check:            http://127.0.0.1:8000/v1/health"
echo " Disease Presets:         http://127.0.0.1:8000/v1/presets"
echo " OCR & Report Upload:     Enabled (Multimodal + Gemini 2.5)"
echo " Press Ctrl+C to stop."
echo "=========================================================="

if [ -f "/tmp/test_venv/bin/uvicorn" ]; then
    /tmp/test_venv/bin/uvicorn main:app --app-dir "${SCRIPT_DIR}/application" --host 127.0.0.1 --port 8000 --reload
else
    python3 -m uvicorn main:app --app-dir "${SCRIPT_DIR}/application" --host 127.0.0.1 --port 8000 --reload
fi
