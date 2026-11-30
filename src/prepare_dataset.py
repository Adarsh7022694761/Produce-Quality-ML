
import random
import shutil
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "dataset" / "raw"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

GRADES = [
    "Grade A (Export Quality)",
    "Grade B (Standard Mandi)",
    "Grade C (Processing / Low Grade)",
]


def map_folder_to_grade(folder_name: str) -> str | None:
    name = folder_name.lower()
    if any(k in name for k in ["fresh", "healthy", "ripe", "good", "grade_a", "grade a"]):
        return "Grade A (Export Quality)"
    if any(k in name for k in ["medium", "average", "moderate", "grade_b", "grade b"]):
        return "Grade B (Standard Mandi)"
    if any(k in name for k in ["rotten", "stale", "spoiled", "mold", "bad", "damaged", "grade_c", "grade c"]):
        return "Grade C (Processing / Low Grade)"
    return None


def generate_starter_dataset(samples_per_grade: int = 60):
    print("No images in dataset/raw — generating starter training & validation images...")
    rng = np.random.default_rng(42)

    for grade in GRADES:
        for idx in range(samples_per_grade):
            subset = "train" if idx < int(samples_per_grade * 0.8) else "val"
            out_dir = ROOT / "dataset" / subset / grade
            out_dir.mkdir(parents=True, exist_ok=True)

            canvas = np.full((224, 224, 3), rng.integers(230, 250), dtype=np.uint8)
            cx, cy = int(rng.integers(95, 130)), int(rng.integers(95, 130))
            radius = int(rng.integers(55, 75))

            if grade == "Grade A (Export Quality)":
                color = (int(rng.integers(20, 50)), int(rng.integers(140, 210)), int(rng.integers(180, 240)))
                cv2.circle(canvas, (cx, cy), radius, color, -1)
            elif grade == "Grade B (Standard Mandi)":
                color = (int(rng.integers(40, 75)), int(rng.integers(120, 165)), int(rng.integers(140, 185)))
                cv2.circle(canvas, (cx, cy), radius, color, -1)
                for _ in range(3):
                    sx, sy = cx + int(rng.integers(-30, 30)), cy + int(rng.integers(-30, 30))
                    cv2.circle(canvas, (sx, sy), int(rng.integers(4, 8)), (45, 65, 80), -1)
            else:
                color = (int(rng.integers(45, 70)), int(rng.integers(75, 110)), int(rng.integers(85, 120)))
                cv2.circle(canvas, (cx, cy), radius, color, -1)
                for _ in range(10):
                    sx, sy = cx + int(rng.integers(-38, 38)), cy + int(rng.integers(-38, 38))
                    cv2.circle(canvas, (sx, sy), int(rng.integers(7, 15)), (25, 35, 45), -1)

            cv2.imwrite(str(out_dir / f"sample_{idx}.jpg"), canvas)

    print(f"Created {samples_per_grade} images per grade in dataset/train and dataset/val.")


def build_splits(val_ratio: float = 0.2, max_per_class: int = 800):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    buckets = {g: [] for g in GRADES}

    for path in RAW_DIR.rglob("*"):
        if path.suffix.lower() in VALID_EXTS:
            grade = map_folder_to_grade(path.parent.name)
            if grade:
                buckets[grade].append(path)

    if sum(len(v) for v in buckets.values()) == 0:
        generate_starter_dataset()
        return

    random.seed(42)
    for grade, files in buckets.items():
        if not files:
            continue
        random.shuffle(files)
        selected = files[:max_per_class]
        split_idx = int(len(selected) * (1 - val_ratio))

        for subset, items in [("train", selected[:split_idx]), ("val", selected[split_idx:])]:
            out_dir = ROOT / "dataset" / subset / grade
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, src_file in enumerate(items):
                shutil.copy2(src_file, out_dir / f"{idx}_{src_file.name}")

        print(f"{grade}: {split_idx} train, {len(selected) - split_idx} val images")


if __name__ == "__main__":
    build_splits()
