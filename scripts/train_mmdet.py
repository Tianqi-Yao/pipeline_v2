"""Training entry point for MMDetection.

Usage:
    conda activate mmdet
    python scripts/train_mmdet.py

The CONFIG file should `_base_ = [...]` inherit from
models/mmdetection/configs/ to avoid duplicating defaults.
"""
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner

# ============================================================
# Hyperparameters
# ============================================================
CONFIG = "configs/mmdetection/exp01.py"
NAME   = "exp01"
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    cfg = Config.fromfile(str(PROJECT_ROOT / CONFIG))
    cfg.work_dir = str(PROJECT_ROOT / "outputs" / "mmdetection" / NAME)

    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == "__main__":
    main()
