from pathlib import Path
import cv2
import numpy as np

MODEL_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "best_quality.pt"

CATEGORY_WEIGHTS = {
    "vegetable": {"freshness": 0.35, "blemish": 0.40, "texture": 0.15, "uniformity": 0.10},
    "fruit": {"freshness": 0.40, "blemish": 0.35, "texture": 0.10, "uniformity": 0.15},
    "seed": {"freshness": 0.20, "blemish": 0.40, "texture": 0.25, "uniformity": 0.15},
    "crop": {"freshness": 0.30, "blemish": 0.40, "texture": 0.15, "uniformity": 0.15},
}

PRICE_HINTS = {
    "Grade A (Export Quality)": "+10% premium above base mandi price",
    "Grade B (Standard Mandi)": "Standard mandi reserve price",
    "Grade C (Processing / Low Grade)": "Discounted bulk rate recommended",
}

_YOLO_MODEL = None


def _get_yolo_model():
    global _YOLO_MODEL
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL
    if not MODEL_WEIGHTS.exists():
        return None
    try:
        from ultralytics import YOLO
        _YOLO_MODEL = YOLO(str(MODEL_WEIGHTS))
        return _YOLO_MODEL
    except Exception:
        return None


def _extract_visual_metrics(bgr: np.ndarray) -> dict:
    img = cv2.resize(bgr, (320, 320))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    fg_mask = ((sat > 28) | (val < 225)).astype(np.uint8) * 255
    if cv2.countNonZero(fg_mask) < 500:
        fg_mask = np.ones_like(sat, dtype=np.uint8) * 255

    mean_sat = float(cv2.mean(sat, mask=fg_mask)[0])
    mean_val = float(cv2.mean(val, mask=fg_mask)[0])
    freshness_index = min(100.0, round((mean_sat / 180.0) * 65.0 + (mean_val / 255.0) * 35.0, 1))

    l_chan = lab[:, :, 0]
    dark_pixels = ((l_chan < 68) & (fg_mask > 0)).astype(np.uint8)
    fg_count = max(1, cv2.countNonZero(fg_mask))
    blemish_percent = round((cv2.countNonZero(dark_pixels) / fg_count) * 100.0, 1)
    blemish_score = max(0.0, min(100.0, 100.0 - (blemish_percent * 2.4)))

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    texture_score = min(100.0, round((min(lap_var, 600.0) / 600.0) * 100.0, 1))

    _, std_hue = cv2.meanStdDev(hsv[:, :, 0], mask=fg_mask)
    hue_std = float(std_hue[0][0])
    uniformity_score = max(0.0, min(100.0, round(100.0 - (hue_std * 1.4), 1)))

    return {
        "freshness_index": freshness_index,
        "blemish_percent": blemish_percent,
        "blemish_score": blemish_score,
        "texture_score": texture_score,
        "uniformity_score": uniformity_score,
    }


def predict_produce_quality(image_bytes: bytes, produce_type: str = "crop") -> dict:
    category = produce_type.strip().lower()
    if category not in CATEGORY_WEIGHTS:
        category = "crop"

    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image. Provide a valid JPG, PNG, or WEBP file.")

    vis = _extract_visual_metrics(bgr)
    w = CATEGORY_WEIGHTS[category]
    heuristic_score = round(
        vis["freshness_index"] * w["freshness"]
        + vis["blemish_score"] * w["blemish"]
        + vis["texture_score"] * w["texture"]
        + vis["uniformity_score"] * w["uniformity"]
        , 1
    )

    yolo_model = _get_yolo_model()
    if yolo_model is not None:
        res = yolo_model.predict(bgr, verbose=False)[0]
        top_idx = int(res.probs.top1)
        conf = round(float(res.probs.top1conf) * 100, 1)
        grade = res.names[top_idx]
        engine = "Hybrid-YOLOv8-OpenCV"
        quality_score = heuristic_score
        confidence = f"{conf}%"
    else:
        engine = "OpenCV-HSV-LAB-Feature-Model"
        quality_score = heuristic_score
        if quality_score >= 76.0:
            grade = "Grade A (Export Quality)"
        elif quality_score >= 52.0:
            grade = "Grade B (Standard Mandi)"
        else:
            grade = "Grade C (Processing / Low Grade)"
        conf = round(min(96.5, 72.0 + abs(quality_score - 64.0) * 0.6), 1)
        confidence = f"{conf}%"

    price_rec = PRICE_HINTS.get(grade, "Standard mandi reserve price")
    metrics_out = {
        "freshness_index": vis["freshness_index"],
        "blemish_percent": vis["blemish_percent"],
        "texture_score": vis["texture_score"],
        "uniformity_score": vis["uniformity_score"],
    }

    return {
        "engine": engine,
        "produce_type": category,
        "grade": grade,
        "quality_score": quality_score,
        "confidence": confidence,
        "metrics": metrics_out,
        "price_recommendation": price_rec,
        "summary": (
            f"{grade} ({quality_score}/100) • "
            f"Freshness {vis['freshness_index']}% • Blemishes {vis['blemish_percent']}%"
        ),
    }