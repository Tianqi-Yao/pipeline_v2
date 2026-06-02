"""Training entry point for Ultralytics YOLO instance segmentation.

Usage:
    conda activate yolo-seg
    python scripts/train_ultralytics.py

Edit the hyperparameters block below to change experiment settings.
"""
from pathlib import Path

import wandb
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

# ============================================================
# Hyperparameters
# ============================================================
DATA          = "data/SWD_64mp_v1_tiled/data.yaml"
MODEL         = "yolo11n-seg.pt"          # or path to a custom .yaml architecture
EPOCHS        = 1000
IMGSZ         = 640
BATCH         = 4
NAME          = "exp01_tiled"

USE_WANDB     = True
WANDB_PROJECT = "pipeline_v2-ultralytics"
WANDB_ENTITY  = None                       # set to your wandb team/user, or leave None
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs" / "ultralytics"


def main():
    if USE_WANDB:
        # Ultralytics' wandb callback is gated by SETTINGS["wandb"], evaluated at
        # callback module import time. Without `yolo settings wandb=True` (persisted
        # to ~/.config/Ultralytics/settings.yaml), the callback is a no-op even if
        # we call wandb.init() here.
        assert SETTINGS["wandb"] is True, (
            "Run `yolo settings wandb=True` once to enable Ultralytics' wandb callback."
        )
        wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=NAME,
            config={"data": DATA, "model": MODEL, "epochs": EPOCHS,
                    "imgsz": IMGSZ, "batch": BATCH},
        )

    model = YOLO(MODEL)
    model.train(
        data=str(PROJECT_ROOT / DATA),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        project=str(OUT_DIR),
        name=NAME,
    )

    if USE_WANDB:
        wandb.finish()


if __name__ == "__main__":
    main()
