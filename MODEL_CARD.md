# Model Card & Update Log — Produce Quality Classifier

## Current Release: v1.0.0
- **Supported Categories:** `vegetable`, `fruit`, `seed`, `crop`
- **Output Classes:**
  1. `Grade A (Export Quality)` — Score >= 76
  2. `Grade B (Standard Mandi)` — Score 52 to 75.9
  3. `Grade C (Processing / Low Grade)` — Score < 52
- **Features Evaluated:** HSV Color Vibrancy, CIE LAB Dark-Spot/Rot Blemish %, Laplacian Texture Sharpness, Hue Uniformity.

## Changelog & Experiment Updates
| Date | Version | Changes Made | Validation Notes |
| :--- | :--- | :--- | :--- |
| 2026-11-30 | v1.0.0 | Initial OpenCV HSV/LAB feature classifier + YOLOv8 training pipeline + FastAPI endpoint | Verified on synthetic & local test images |
| 2026-11-30 | v1.1.0 | Added dataset pipeline (src/prepare_dataset.py), trained YOLO classifier weights, and interactive demo.html | Verified API on port 8001 |
