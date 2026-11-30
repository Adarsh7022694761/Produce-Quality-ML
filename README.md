# AgriConnect AI — Produce Quality Grading ML Module

Computer vision quality-grading module for **AgriConnect AI** that classifies uploaded images of **vegetables, fruits, seeds, and crops** into actionable market grades (`Grade A`, `Grade B`, `Grade C`).

## Project Structure
- `src/quality_classifier.py`: Feature-extraction and YOLOv8 inference engine.
- `src/train_model.py`: YOLOv8 image classification training pipeline.
- `src/test_predict.py`: CLI test script for local image validation.
- `src/api.py`: FastAPI REST endpoint (`POST /predict-quality`) for platform integration.
- `MODEL_CARD.md`: Version history, model metrics, and dataset updates log.

## Quick Start
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\test_predict.py
uvicorn src.api:app --reload