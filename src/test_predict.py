import json
import sys
from pathlib import Path
import cv2
import numpy as np
from quality_classifier import predict_produce_quality

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "samples" / "sample_produce.jpg"


def create_sample_image():
    canvas = np.full((320, 320, 3), 245, dtype=np.uint8)
    cv2.circle(canvas, (160, 160), 95, (32, 48, 215), -1)  # Vibrant red produce sample
    cv2.ellipse(canvas, (160, 72), (24, 10), 0, 0, 360, (34, 139, 34), -1)
    cv2.imwrite(str(SAMPLE_PATH), canvas)


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        img_path = Path(sys.argv[1])
        category = sys.argv[2] if len(sys.argv) >= 3 else "vegetable"
    else:
        create_sample_image()
        img_path = SAMPLE_PATH
        category = "vegetable"

    result = predict_produce_quality(img_path.read_bytes(), category)
    print(json.dumps(result, indent=2))