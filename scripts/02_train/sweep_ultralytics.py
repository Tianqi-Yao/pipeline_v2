"""YAML-driven Ultralytics training sweep.

Edit  configs/ultralytics/sweep<N>.yaml  to define experiments — do NOT edit
this script when running a new sweep. Each YAML has two blocks:

    common:  defaults applied to every run
    runs:    list of per-run overrides; each merges on top of common

Per run, one wandb run is started; failures (OOM etc.) are logged and the
sweep moves on. GPU memory is cleared between runs. With SKIP_DONE=True an
already-existing output dir for a run is treated as "done" and skipped, so
you can rerun the script after a crash to resume.

Usage:
    conda activate yolo-seg
    yolo settings wandb=True       # one-time, if not already
    python scripts/02_train/sweep_ultralytics.py
"""
from pathlib import Path
import gc
import logging
import sys
import traceback

import rootutils
import torch
import wandb
import yaml
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

# ============================================================
# Hyperparameters (about how the sweep is driven, not the runs themselves)
# ============================================================
SWEEP_CONFIG = "configs/ultralytics/sweep01.yaml"
SKIP_DONE    = True       # skip runs whose output dir already exists (resume after crash)
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)
OUT_DIR = PROJECT_ROOT / "outputs" / "ultralytics"

log = logging.getLogger("sweep_ultralytics")


def setup_logging(stem: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(OUT_DIR / f"{stem}.log", mode="w"); fh.setFormatter(fmt); log.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout);                       sh.setFormatter(fmt); log.addHandler(sh)


def load_sweep(path: Path) -> tuple[dict, list[dict]]:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    common = cfg.get("common", {}) or {}
    runs = cfg.get("runs", []) or []
    if not runs:
        raise ValueError(f"No `runs:` defined in {path}")
    # Each run merges OVER common
    merged = [{**common, **r} for r in runs]
    # Sanity: each run must have name + model + batch
    for i, r in enumerate(merged):
        for key in ("name", "model", "batch", "data", "epochs", "imgsz"):
            if key not in r:
                raise ValueError(f"runs[{i}] missing '{key}': {r}")
    return common, merged


# Keys consumed by THIS script (sweep harness). Everything else in cfg is
# forwarded as a kwarg to ultralytics' model.train(), so any official train()
# arg (lr0, optimizer, patience, mosaic, hsv_h, ...) can appear in the YAML.
RESERVED_KEYS = {"name", "model", "use_wandb", "wandb_project", "wandb_entity"}


def train_one(cfg: dict):
    use_wandb = cfg.get("use_wandb", True)
    if use_wandb:
        assert SETTINGS["wandb"] is True, (
            "Run `yolo settings wandb=True` once to enable Ultralytics' wandb callback."
        )
        wandb.init(
            project=cfg.get("wandb_project"),
            entity=cfg.get("wandb_entity"),
            name=cfg["name"],
            config=cfg,
            reinit=True,
        )

    train_kwargs = {k: v for k, v in cfg.items() if k not in RESERVED_KEYS}
    train_kwargs["data"]    = str(PROJECT_ROOT / cfg["data"])   # resolve to abs path
    train_kwargs["project"] = str(OUT_DIR / cfg["wandb_project"])
    train_kwargs["name"]    = cfg["name"]

    yolo = YOLO(cfg["model"])
    yolo.train(**train_kwargs)

    if use_wandb:
        wandb.finish()


def main():
    sweep_path = PROJECT_ROOT / SWEEP_CONFIG
    assert sweep_path.exists(), f"Sweep config not found: {sweep_path}"
    setup_logging(sweep_path.stem)

    common, runs = load_sweep(sweep_path)
    log.info(f"Loaded sweep: {sweep_path}")
    log.info(f"  common keys: {sorted(common)}")
    log.info(f"  runs: {len(runs)}")

    n_ok = n_fail = n_skip = 0
    for i, cfg in enumerate(runs, 1):
        run_dir = OUT_DIR / cfg["wandb_project"] / cfg["name"]
        if SKIP_DONE and run_dir.exists():
            n_skip += 1
            log.info(f"[{i}/{len(runs)}] SKIP (output exists): {cfg['name']}")
            continue
        log.info(f"[{i}/{len(runs)}] starting: {cfg['name']}  (model={cfg['model']}, batch={cfg['batch']}, epochs={cfg['epochs']})")
        try:
            train_one(cfg)
            n_ok += 1
            log.info(f"[{i}/{len(runs)}] OK: {cfg['name']}")
        except Exception as e:
            n_fail += 1
            log.error(f"[{i}/{len(runs)}] FAILED: {cfg['name']}  ({type(e).__name__}: {e})")
            log.error(traceback.format_exc())
            if wandb.run is not None:
                try:
                    wandb.finish(exit_code=1)
                except Exception:
                    pass
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    log.info(f"Sweep done: {n_ok} ok / {n_fail} failed / {n_skip} skipped")


if __name__ == "__main__":
    main()
