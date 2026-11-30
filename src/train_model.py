from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
WEIGHTS_OUT = ROOT / "models" / "best_quality.pt"


def train(epochs: int = 15):
    if not (DATASET_DIR / "train").exists():
        print(f"Missing dataset folders at: {DATASET_DIR / 'train'}")
        print("Create train/ and val/ folders with Grade A, Grade B, and Grade C subfolders first.")
        return

    from ultralytics import YOLO

    model = YOLO("yolov8n-cls.pt")
    results = model.train(
        data=str(DATASET_DIR),
        epochs=epochs,
        imgsz=224,
        batch=16,
        project=str(ROOT / "runs"),
        name="quality_cls",
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        shutil.copy(best_weights, WEIGHTS_OUT)
        print(f"Updated production model weights at: {WEIGHTS_OUT}")


if __name__ == "__main__":
    train()