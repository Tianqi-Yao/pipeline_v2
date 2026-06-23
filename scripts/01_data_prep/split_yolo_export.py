"""Reorganize a flat X-AnyLabeling YOLO export into Ultralytics' train/val layout.

Input:  data/<SRC>/
    <stem1>.jpg  <stem1>.txt
    <stem2>.jpg  <stem2>.txt
    ...
    [classes.txt]    # optional, one class per line

Output: data/<DST>/
    images/train/*.jpg
    images/val/*.jpg
    labels/train/*.txt
    labels/val/*.txt
    data.yaml

Usage:
    conda activate yolo-seg
    python scripts/01_data_prep/split_yolo_export.py
"""
from pathlib import Path
import logging
import random
import shutil
import sys

import rootutils
import yaml

# ============================================================
# Hyperparameters
# ============================================================
SRC_DIR        = "data/01_GT/v4_annotated _data_7_folder_ElderFarm2_0820-0911/yolo_format"
DST_DIR        = "data/01_GT/v4_annotated _data_7_folder_ElderFarm2_0820-0911/yolo_format_split"
TRAIN_RATIO    = 0.8                       # ratios should sum to 1.0
VAL_RATIO      = 0.2
TEST_RATIO     = 0                       # set to 0 to skip the test split entirely
SEED           = 42                        # reproducible shuffle
MODE           = "copy"                    # "copy" | "symlink" | "move"
IMG_EXTS       = (".jpg", ".jpeg", ".png")
CLASS_NAMES    = ["insect"]                # used if classes.txt is not present in SRC
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)
SRC = PROJECT_ROOT / SRC_DIR
DST = PROJECT_ROOT / DST_DIR

log = logging.getLogger("split_yolo_export")


def setup_logging(log_path: Path):
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w"); fh.setFormatter(fmt); log.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout);       sh.setFormatter(fmt); log.addHandler(sh)


def transfer(src: Path, dst: Path):
    """Copy / symlink / move from src to dst, depending on MODE."""
    if MODE == "copy":
        shutil.copy2(src, dst)
    elif MODE == "symlink":
        dst.symlink_to(src.resolve())
    elif MODE == "move":
        shutil.move(str(src), str(dst))
    else:
        raise ValueError(f"Unknown MODE: {MODE}")


def main():
    assert SRC.exists(), f"Source not found: {SRC}"
    total_ratio = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
    assert abs(total_ratio - 1.0) < 1e-6, f"TRAIN+VAL+TEST must sum to 1.0, got {total_ratio}"
    assert TRAIN_RATIO > 0 and VAL_RATIO > 0, "TRAIN_RATIO and VAL_RATIO must both be > 0"
    assert TEST_RATIO >= 0, "TEST_RATIO must be >= 0"

    if DST.exists():
        print(f"Removing existing {DST}")
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    setup_logging(DST / "split.log")

    # Discover (image, label) pairs
    imgs = sorted([p for p in SRC.iterdir() if p.suffix.lower() in IMG_EXTS])
    pairs = []
    orphans = []
    for img in imgs:
        lbl = img.with_suffix(".txt")
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            orphans.append(img)
    log.info(f"Found {len(pairs)} (image, label) pairs in {SRC}")
    for o in orphans:
        log.warning(f"  no label, skipped: {o.name}")

    # Shuffle with fixed seed -> reproducible split
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    n = len(pairs)
    n_train = round(n * TRAIN_RATIO)
    n_val   = round(n * VAL_RATIO) if TEST_RATIO > 0 else (n - n_train)   # val absorbs rounding leftover when no test
    n_test  = n - n_train - n_val                                          # whatever remains
    train_pairs = pairs[:n_train]
    val_pairs   = pairs[n_train:n_train + n_val]
    test_pairs  = pairs[n_train + n_val:]
    log.info(
        f"Split: {len(train_pairs)} train / {len(val_pairs)} val / {len(test_pairs)} test  "
        f"(ratios={TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO}, seed={SEED})"
    )

    # Active splits (skip test if TEST_RATIO == 0 even if rounding leaves a stray pair, log it)
    active_splits = [("train", train_pairs), ("val", val_pairs)]
    if TEST_RATIO > 0:
        active_splits.append(("test", test_pairs))
    elif len(test_pairs) > 0:
        log.warning(f"TEST_RATIO=0 but {len(test_pairs)} pair(s) left over after rounding; merging into val")
        val_pairs.extend(test_pairs)

    # Create output dirs + materialize
    for split, sub_pairs in active_splits:
        img_dir = DST / "images" / split
        lbl_dir = DST / "labels" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for img, lbl in sub_pairs:
            transfer(img, img_dir / img.name)
            transfer(lbl, lbl_dir / lbl.name)
        log.info(f"[{split}] wrote {len(sub_pairs)} pairs -> {img_dir.relative_to(PROJECT_ROOT)}")

    # Class names: prefer SRC/classes.txt, else fall back to CLASS_NAMES
    classes_file = SRC / "classes.txt"
    if classes_file.exists():
        names = [ln.strip() for ln in classes_file.read_text().splitlines() if ln.strip()]
        log.info(f"Loaded {len(names)} class names from {classes_file.name}")
    else:
        names = list(CLASS_NAMES)
        log.info(f"No classes.txt; using CLASS_NAMES={names}")

    # data.yaml
    data_cfg = {
        "path":  str(DST),
        "train": "images/train",
        "val":   "images/val",
    }
    if TEST_RATIO > 0:
        data_cfg["test"] = "images/test"
    data_cfg["names"] = {i: n for i, n in enumerate(names)}
    with open(DST / "data.yaml", "w") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False, allow_unicode=True)
    log.info(f"Wrote {DST / 'data.yaml'}  ({MODE} mode)")


if __name__ == "__main__":
    main()
