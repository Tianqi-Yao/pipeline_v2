"""Training entry point for Detectron2.

Usage:
    conda activate det2
    python scripts/train_detectron2.py
"""
from pathlib import Path

from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer, default_setup

# ============================================================
# Hyperparameters
# ============================================================
CONFIG = "configs/detectron2/exp01.yaml"
NAME   = "exp01"
RESUME = False
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def setup_cfg():
    cfg = get_cfg()
    cfg.merge_from_file(str(PROJECT_ROOT / CONFIG))
    cfg.OUTPUT_DIR = str(PROJECT_ROOT / "outputs" / "detectron2" / NAME)
    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    default_setup(cfg, None)
    return cfg


def main():
    cfg = setup_cfg()
    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=RESUME)
    trainer.train()


if __name__ == "__main__":
    main()
