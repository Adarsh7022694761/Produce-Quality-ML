from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from quality_classifier import predict_produce_quality

ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = ROOT / "dataset" / "val"
CHART_OUT = ROOT / "docs" / "confusion_matrix.png"

LABELS = [
    "Grade A (Export Quality)",
    "Grade B (Standard Mandi)",
    "Grade C (Processing / Low Grade)",
]
SHORT_LABELS = ["Grade A", "Grade B", "Grade C"]


def evaluate():
    if not VAL_DIR.exists():
        print(f"Validation directory not found at {VAL_DIR}. Run src/prepare_dataset.py first.")
        return

    y_true, y_pred = [], []
    for label in LABELS:
        folder = VAL_DIR / label
        if not folder.exists():
            continue
        for img_path in folder.glob("*.*"):
            result = predict_produce_quality(img_path.read_bytes(), "crop")
            y_true.append(label)
            y_pred.append(result["grade"])

    if not y_true:
        print("No validation images found.")
        return

    acc = round(accuracy_score(y_true, y_pred) * 100, 2)
    print(f"\nValidation Samples Evaluated: {len(y_true)}")
    print(f"Overall Validation Accuracy: {acc}%\n")
    print(classification_report(y_true, y_pred, labels=LABELS, target_names=SHORT_LABELS, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=SHORT_LABELS)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Greens", colorbar=False)
    plt.title(f"Produce Quality Classifier — Confusion Matrix ({acc}% Acc)")
    plt.tight_layout()
    plt.savefig(CHART_OUT, dpi=150)
    print(f"Saved confusion matrix chart to: {CHART_OUT}")


if __name__ == "__main__":
    evaluate()
