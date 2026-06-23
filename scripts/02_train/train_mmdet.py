"""Training entry point for MMDetection.

Usage:
    conda activate mmdet
    python scripts/02_train/train_mmdet.py

The CONFIG file should `_base_ = [...]` inherit from
models/mmdetection/configs/ to avoid duplicating defaults.
"""
import rootutils
import wandb
from mmengine.config import Config
from mmengine.runner import Runner

# ============================================================
# Hyperparameters
# ============================================================
CONFIG        = "configs/mmdetection/exp01.py"
NAME          = "exp01"

USE_WANDB     = True
WANDB_PROJECT = "pipeline_v2-mmdetection"
WANDB_ENTITY  = None
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)


def main():
    cfg = Config.fromfile(str(PROJECT_ROOT / CONFIG))
    cfg.work_dir = str(PROJECT_ROOT / "outputs" / "mmdetection" / NAME)

    if USE_WANDB:
        # sync_tensorboard picks up mmengine's TB events under work_dir/<ts>/vis_data/
        wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=NAME,
            sync_tensorboard=True,
            config=cfg.to_dict(),
        )

    runner = Runner.from_cfg(cfg)
    runner.train()

    if USE_WANDB:
        wandb.finish()


if __name__ == "__main__":
    main()
