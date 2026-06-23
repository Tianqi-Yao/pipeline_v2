"""Training entry point for Detectron2.

Usage:
    conda activate det2
    python scripts/02_train/train_detectron2.py
"""
from pathlib import Path

import rootutils
import wandb
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer, default_setup

# ============================================================
# Hyperparameters
# ============================================================
CONFIG        = "configs/detectron2/exp01.yaml"
NAME          = "exp01"
RESUME        = False

USE_WANDB     = True
WANDB_PROJECT = "pipeline_v2-detectron2"
WANDB_ENTITY  = None
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)


def setup_cfg():
    cfg = get_cfg()
    cfg.merge_from_file(str(PROJECT_ROOT / CONFIG))
    cfg.OUTPUT_DIR = str(PROJECT_ROOT / "outputs" / "detectron2" / NAME)
    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    default_setup(cfg, None)
    return cfg


def main():
    cfg = setup_cfg()

    if USE_WANDB:
        # Detectron2 writes TB events to OUTPUT_DIR; sync_tensorboard mirrors them to wandb.
        wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=NAME,
            sync_tensorboard=True,
            config=dict(cfg),
        )

    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=RESUME)
    trainer.train()

    if USE_WANDB:
        wandb.finish()


if __name__ == "__main__":
    main()
