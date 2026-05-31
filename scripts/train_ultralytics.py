"""Training entry point for Ultralytics YOLO instance segmentation.

Usage:
    conda activate yolo-seg
    python scripts/train_ultralytics.py

Edit the hyperparameters block below to change experiment settings.
"""
from pathlib import Path

from ultralytics import YOLO

# ============================================================
# Hyperparameters
# ============================================================
DATA    = "data/SWD_64mp_v1/data.yaml"
MODEL   = "yolo11n-seg.pt"        # or path to a custom .yaml architecture
EPOCHS  = 100
IMGSZ   = 1280
BATCH   = 4
NAME    = "exp01"
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs" / "ultralytics"


def main():
    model = YOLO(MODEL)
    model.train(
        data=str(PROJECT_ROOT / DATA),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        project=str(OUT_DIR),
        name=NAME,
    )


if __name__ == "__main__":
    main()
