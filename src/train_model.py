from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
WEIGHTS_OUT = ROOT / "models" / "best_quality.pt"


def train(epochs: int = 10):
    if not (DATASET_DIR / "train").exists():
        print(f"Dataset not found at {DATASET_DIR / 'train'}. Run src/prepare_dataset.py first.")
        return

    from ultralytics import YOLO

    try:
        model = YOLO("yolo26n-cls.pt")
    except Exception:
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
        shutil.copy2(best_weights, WEIGHTS_OUT)
        metrics = model.val(data=str(DATASET_DIR))
        top1 = round(float(metrics.top1) * 100, 2)
        print(f"\nSaved trained model to: {WEIGHTS_OUT}")
        print(f"Validation Top-1 Accuracy: {top1}%")


if __name__ == "__main__":
    train()