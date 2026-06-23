"""Tile large images + YOLO polygon labels into smaller patches.

A no-PIL, no-shapely alternative to SAHI's sliced training-data preparation:
    - cv2.imread / cv2.imwrite for I/O (much faster than PIL on large JPEGs)
    - Sutherland-Hodgman polygon clipping against the axis-aligned tile rect
      (closed-form, no shapely)

Input layout:  data/<SRC>/{images,labels}/{train,val}/*.{jpg,txt}
Output layout: data/<DST>/{images,labels}/{train,val}/*.{jpg,txt}  +  data.yaml

Usage:
    conda activate yolo-seg
    python scripts/01_data_prep/tile_dataset.py
"""
from pathlib import Path
import logging
import random
import shutil
import sys

import rootutils
import cv2
import numpy as np
import yaml

log = logging.getLogger("tile_dataset")


def setup_logging(log_path: Path):
    """Configure the module logger with stdout + file handlers, both timestamped."""
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)

# ============================================================
# Hyperparameters
# ============================================================
SRC_ROOT          = "data/01_GT/v4_annotated _data_7_folder_ElderFarm2_0820-0911/yolo_format_split"
DST_ROOT          = "data/01_GT/v4_annotated _data_7_folder_ElderFarm2_0820-0911/yolo_format_split_tiled"
TILE_SIZE         = 2560
STRIDE            = int(TILE_SIZE - TILE_SIZE * 0.20)  # 128 px overlap (20%)
SPLITS            = ["train", "val"]
MIN_AREA_FRAC        = 0.10                 # drop a polygon if <10% of its area remains after clip
MIN_POLY_POINTS      = 3                    # degenerate after clip if <3 points
NEGATIVE_SAMPLE_RATE = 1                  # fraction of empty (no-instance) tiles to keep; 0.0 = none, 1.0 = all
NEGATIVE_SEED        = 42                   # for reproducible negative subsampling
JPEG_QUALITY         = 95
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)
SRC = PROJECT_ROOT / SRC_ROOT
DST = PROJECT_ROOT / DST_ROOT

_neg_rng = random.Random(NEGATIVE_SEED)


# ---------- Sutherland-Hodgman polygon clipping ----------

def _clip_one_edge(poly: np.ndarray, axis: int, value: float, keep_greater: bool) -> np.ndarray:
    """Clip polygon against a single axis-aligned half-plane."""
    if len(poly) == 0:
        return poly
    out = []
    n = len(poly)
    for i in range(n):
        curr = poly[i]
        prev = poly[i - 1]
        curr_in = (curr[axis] >= value) if keep_greater else (curr[axis] <= value)
        prev_in = (prev[axis] >= value) if keep_greater else (prev[axis] <= value)
        if curr_in:
            if not prev_in:
                t = (value - prev[axis]) / (curr[axis] - prev[axis])
                out.append(prev + t * (curr - prev))
            out.append(curr)
        elif prev_in:
            t = (value - prev[axis]) / (curr[axis] - prev[axis])
            out.append(prev + t * (curr - prev))
    return np.array(out, dtype=np.float64) if out else np.empty((0, 2))


def clip_polygon(poly: np.ndarray, x_min: float, y_min: float, x_max: float, y_max: float) -> np.ndarray:
    """Clip polygon (N,2) against axis-aligned rect. Returns possibly empty (M,2) array."""
    p = poly
    p = _clip_one_edge(p, axis=0, value=x_min, keep_greater=True)
    p = _clip_one_edge(p, axis=0, value=x_max, keep_greater=False)
    p = _clip_one_edge(p, axis=1, value=y_min, keep_greater=True)
    p = _clip_one_edge(p, axis=1, value=y_max, keep_greater=False)
    return p


def polygon_area(poly: np.ndarray) -> float:
    """Shoelace formula. Returns unsigned area."""
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


# ---------- tile position planning ----------

def tile_positions(img_size: int, tile: int, stride: int) -> list[int]:
    """Generate tile origins so the LAST tile ends exactly at img_size (snap-back)."""
    if img_size <= tile:
        return [0]
    pos = list(range(0, img_size - tile + 1, stride))
    if pos[-1] != img_size - tile:
        pos.append(img_size - tile)
    return pos


# ---------- label I/O ----------

def read_yolo_seg_labels(path: Path) -> list[tuple[int, np.ndarray]]:
    """Parse YOLO seg label file: lines of `cls x1 y1 x2 y2 ... xn yn` (normalized).
    Returns list of (class_id, polygon_norm) where polygon_norm is (N,2) in [0,1].
    """
    if not path.exists():
        return []
    items = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:           # cls + at least 3 (x,y) pairs
                continue
            cls = int(parts[0])
            coords = np.array(parts[1:], dtype=np.float64).reshape(-1, 2)
            items.append((cls, coords))
    return items


def write_yolo_seg_labels(path: Path, items: list[tuple[int, np.ndarray]]):
    """Write list of (class_id, normalized polygon) to YOLO seg label file."""
    with open(path, "w") as f:
        for cls, poly in items:
            flat = " ".join(f"{v:.6f}" for v in poly.flatten())
            f.write(f"{cls} {flat}\n")


# ---------- main tiling logic ----------

def process_image(img_path: Path, lbl_path: Path, out_img_dir: Path, out_lbl_dir: Path) -> tuple[int, int]:
    """Tile a single image + label. Returns (n_tiles_written, n_instances_kept)."""
    img = cv2.imread(str(img_path))
    if img is None:
        log.warning(f"failed to read {img_path}")
        return 0, 0, 0
    H, W = img.shape[:2]

    # Parse labels and convert to absolute pixel coords once
    abs_polys = []   # list of (cls, polygon_abs_xy, area_orig)
    for cls, poly_n in read_yolo_seg_labels(lbl_path):
        poly = poly_n * np.array([W, H])
        abs_polys.append((cls, poly, polygon_area(poly)))

    xs = tile_positions(W, TILE_SIZE, STRIDE)
    ys = tile_positions(H, TILE_SIZE, STRIDE)

    n_tiles = 0
    n_inst  = 0
    n_neg   = 0
    stem    = img_path.stem

    for y0 in ys:
        for x0 in xs:
            x1, y1 = x0 + TILE_SIZE, y0 + TILE_SIZE

            kept = []
            for cls, poly, area_orig in abs_polys:
                # Cheap bbox prefilter before doing the clip math
                pmin = poly.min(axis=0); pmax = poly.max(axis=0)
                if pmax[0] < x0 or pmin[0] > x1 or pmax[1] < y0 or pmin[1] > y1:
                    continue
                clipped = clip_polygon(poly, x0, y0, x1, y1)
                if len(clipped) < MIN_POLY_POINTS:
                    continue
                if polygon_area(clipped) < MIN_AREA_FRAC * area_orig:
                    continue
                # Translate to tile-local + normalize
                local = (clipped - np.array([x0, y0])) / TILE_SIZE
                kept.append((cls, local))

            if not kept:
                if _neg_rng.random() >= NEGATIVE_SAMPLE_RATE:
                    continue
                n_neg += 1

            tile_img = img[y0:y1, x0:x1]
            tile_name = f"{stem}_y{y0}_x{x0}"
            cv2.imwrite(str(out_img_dir / f"{tile_name}.jpg"), tile_img,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            write_yolo_seg_labels(out_lbl_dir / f"{tile_name}.txt", kept)
            n_tiles += 1
            n_inst += len(kept)

    return n_tiles, n_inst, n_neg


def main():
    assert SRC.exists(), f"Source not found: {SRC}"
    if DST.exists():
        # Pre-logging notice (DST is about to be wiped, so log lives elsewhere first)
        print(f"Removing existing {DST}")
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    setup_logging(DST / "tile.log")

    for split in SPLITS:
        in_img_dir  = SRC / "images" / split
        in_lbl_dir  = SRC / "labels" / split
        out_img_dir = DST / "images" / split
        out_lbl_dir = DST / "labels" / split
        out_img_dir.mkdir(parents=True)
        out_lbl_dir.mkdir(parents=True)

        imgs = sorted(in_img_dir.glob("*.jpg"))
        log.info(f"[{split}] {len(imgs)} source images")
        split_tiles = split_inst = split_neg = 0
        for img_path in imgs:
            lbl_path = in_lbl_dir / f"{img_path.stem}.txt"
            n_t, n_i, n_n = process_image(img_path, lbl_path, out_img_dir, out_lbl_dir)
            split_tiles += n_t
            split_inst  += n_i
            split_neg   += n_n
            log.info(f"  {img_path.name}: {n_t} tiles ({n_n} neg), {n_i} instances")
        log.info(f"[{split}] total: {split_tiles} tiles ({split_neg} neg), {split_inst} instances")

    # data.yaml for the tiled dataset
    with open(SRC / "data.yaml") as f:
        src_cfg = yaml.safe_load(f)
    dst_cfg = {
        "path": str(DST),
        "train": "images/train",
        "val": "images/val",
        "names": src_cfg["names"],
    }
    with open(DST / "data.yaml", "w") as f:
        yaml.safe_dump(dst_cfg, f, sort_keys=False, allow_unicode=True)
    log.info(f"Wrote {DST / 'data.yaml'}")


if __name__ == "__main__":
    main()
