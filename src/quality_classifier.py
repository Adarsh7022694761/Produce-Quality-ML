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


def _predict_yolo(image_bytes: bytes, produce_type: str) -> dict | None:
    if not MODEL_WEIGHTS.exists():
        return None
    try:
        from ultralytics import YOLO

        arr = np.frombuffer(image_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        model = YOLO(str(MODEL_WEIGHTS))
        res = model.predict(bgr, verbose=False)[0]
        top_idx = int(res.probs.top1)
        conf = round(float(res.probs.top1conf) * 100, 1)
        grade = res.names[top_idx]
        return {
            "engine": "YOLOv8-Classifier",
            "produce_type": produce_type,
            "grade": grade,
            "quality_score": conf,
            "confidence": f"{conf}%",
            "metrics": {},
            "summary": f"YOLOv8 classified {produce_type} as {grade} ({conf}% confidence).",
        }
    except Exception:
        return None


def predict_produce_quality(image_bytes: bytes, produce_type: str = "crop") -> dict:
    category = produce_type.strip().lower()
    if category not in CATEGORY_WEIGHTS:
        category = "crop"

    yolo_out = _predict_yolo(image_bytes, category)
    if yolo_out:
        return yolo_out

    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image. Provide a valid JPG, PNG, or WEBP file.")

    img = cv2.resize(bgr, (320, 320))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Isolate foreground produce from bright/neutral backgrounds
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    fg_mask = ((sat > 28) | (val < 225)).astype(np.uint8) * 255
    if cv2.countNonZero(fg_mask) < 500:
        fg_mask = np.ones_like(sat, dtype=np.uint8) * 255

    # 1. Color vibrancy / freshness index
    mean_sat = float(cv2.mean(sat, mask=fg_mask)[0])
    mean_val = float(cv2.mean(val, mask=fg_mask)[0])
    freshness_index = min(100.0, round((mean_sat / 180.0) * 65.0 + (mean_val / 255.0) * 35.0, 1))

    # 2. Blemish / dark-spot / rot detection in CIE LAB luminance
    l_chan = lab[:, :, 0]
    dark_pixels = ((l_chan < 68) & (fg_mask > 0)).astype(np.uint8)
    fg_count = max(1, cv2.countNonZero(fg_mask))
    blemish_percent = round((cv2.countNonZero(dark_pixels) / fg_count) * 100.0, 1)
    blemish_score = max(0.0, min(100.0, 100.0 - (blemish_percent * 2.4)))

    # 3. Surface texture sharpness via Laplacian variance
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    texture_score = min(100.0, round((min(lap_var, 600.0) / 600.0) * 100.0, 1))

    # 4. Color uniformity (lower hue std-dev indicates consistent ripeness/batch sorting)
    _, std_hue = cv2.meanStdDev(hsv[:, :, 0], mask=fg_mask)
    hue_std = float(std_hue[0][0])
    uniformity_score = max(0.0, min(100.0, round(100.0 - (hue_std * 1.4), 1)))

    w = CATEGORY_WEIGHTS[category]
    quality_score = round(
        freshness_index * w["freshness"]
        + blemish_score * w["blemish"]
        + texture_score * w["texture"]
        + uniformity_score * w["uniformity"],
        1,
    )

    if quality_score >= 76.0:
        grade = "Grade A (Export Quality)"
        price_recommendation = "+10% premium above base mandi price"
    elif quality_score >= 52.0:
        grade = "Grade B (Standard Mandi)"
        price_recommendation = "Standard mandi reserve price"
    else:
        grade = "Grade C (Processing / Low Grade)"
        price_recommendation = "Discounted bulk rate recommended"

    confidence = round(min(96.5, 72.0 + abs(quality_score - 64.0) * 0.6), 1)

    return {
        "engine": "OpenCV-HSV-LAB-Feature-Model",
        "produce_type": category,
        "grade": grade,
        "quality_score": quality_score,
        "confidence": f"{confidence}%",
        "metrics": {
            "freshness_index": freshness_index,
            "blemish_percent": blemish_percent,
            "texture_score": texture_score,
            "uniformity_score": uniformity_score,
        },
        "price_recommendation": price_recommendation,
        "summary": f"{grade} ({quality_score}/100) • Freshness {freshness_index}% • Blemishes {blemish_percent}%",
    }