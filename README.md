@'
# AgriConnect AI — Produce Quality Grading ML Module

Computer vision and deep learning quality-grading module for **AgriConnect AI** that classifies uploaded images of **vegetables, fruits, seeds, and crops** into market-ready grades (`Grade A`, `Grade B`, `Grade C`) with freshness, blemish, and pricing recommendations.

## Model Architecture
- **Primary Classifier:** Fine-tuned YOLOv8 Image Classifier (`models/best_quality.pt`) trained on multi-grade produce datasets.
- **Visual Feature Diagnostics (OpenCV):** Extracts HSV color vibrancy (`freshness_index`), CIE LAB dark-spot/rot ratio (`blemish_percent`), Laplacian surface sharpness (`texture_score`), and hue consistency (`uniformity_score`).
- **Serving Layer:** FastAPI REST microservice (`src/api.py`) exposing `POST /predict-quality`.

## Validation Performance
![Confusion Matrix](docs/confusion_matrix.png)

## Quick Start
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run local sample prediction
python src\test_predict.py

# 2. Evaluate on validation set & regenerate confusion matrix
python src\evaluate_model.py

# 3. Start the REST API server
uvicorn src.api:app --reload --port 8001