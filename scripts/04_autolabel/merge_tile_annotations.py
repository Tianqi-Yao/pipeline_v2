"""Merge per-tile X-AnyLabeling annotations back to original image coords.

Workflow:
    1. tile_for_inference.py creates  data/<DATASET>_tiled/<orig_stem>/  tiles
    2. X-AnyLabeling labels each tile, saving LabelMe JSON beside each .jpg
    3. This script merges those JSONs into ONE LabelMe JSON per original image,
       written next to the original image (so X-AnyLabeling auto-loads it).

Duplicate handling: 20% overlap means some instances appear in two tiles.
Mask-based polygon IoU; if IoU > threshold, keep the one with larger area.

Usage:
    conda activate yolo-seg
    python scripts/04_autolabel/merge_tile_annotations.py
"""
import json
import re
from pathlib import Path

import rootutils
import cv2
import numpy as np

# ============================================================
# Hyperparameters
# ============================================================
TILES_DIR          = "data/02_Predict/ElderFarm2_0820-0911_dedup_tiled"      # subdirs from tile_for_inference.py
ORIG_IMAGES_DIR    = "data/02_Predict/ElderFarm2_0820-0911_dedup"            # original (untiled) images
IOU_THRESHOLD      = 0.5                                     # mask-IoU NMS threshold
WRITE_NEXT_TO_ORIG = True                                    # write JSON beside orig image (X-AnyLabeling auto-loads)
OUT_DIR            = "data/02_Predict/ElderFarm2_0820-0911_dedup_merged"      # used only if WRITE_NEXT_TO_ORIG=False
OVERWRITE          = True
IMG_EXTS           = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)
TILE_RE = re.compile(r"_y(\d+)_x(\d+)$")


def parse_tile_origin(stem: str):
    """Extract (Y, X) from `<orig_stem>_y<Y>_x<X>`. Returns (None, None) if no match."""
    m = TILE_RE.search(stem)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def polygon_iou(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Mask-based polygon IoU. Allocates a mask only over the union bbox -> cheap
    even when polygons live in 9248x6944 coords."""
    a_min, a_max = poly_a.min(axis=0), poly_a.max(axis=0)
    b_min, b_max = poly_b.min(axis=0), poly_b.max(axis=0)
    # Bbox prefilter
    if a_max[0] < b_min[0] or b_max[0] < a_min[0] or a_max[1] < b_min[1] or b_max[1] < a_min[1]:
        return 0.0

    x_min = int(min(a_min[0], b_min[0]))
    y_min = int(min(a_min[1], b_min[1]))
    x_max = int(max(a_max[0], b_max[0])) + 1
    y_max = int(max(a_max[1], b_max[1])) + 1
    w, h = x_max - x_min, y_max - y_min
    if w <= 0 or h <= 0:
        return 0.0

    offset = np.array([x_min, y_min])
    mask_a = np.zeros((h, w), dtype=np.uint8)
    mask_b = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_a, [(poly_a - offset).astype(np.int32)], 1)
    cv2.fillPoly(mask_b, [(poly_b - offset).astype(np.int32)], 1)
    inter = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    return inter / union if union > 0 else 0.0


def nms_polygons(shapes: list, iou_threshold: float) -> list:
    """Greedy NMS: sort by area desc, drop later ones whose IoU > threshold vs any kept."""
    shapes = sorted(shapes, key=lambda s: -s["area"])
    kept = []
    for s in shapes:
        is_dup = False
        for k in kept:
            if k["label"] != s["label"]:
                continue
            if polygon_iou(s["points"], k["points"]) > iou_threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(s)
    return kept


def merge_image(subdir: Path, orig_image_path: Path) -> dict | None:
    """Combine all tile JSONs in `subdir` into a single LabelMe JSON in original-image coords."""
    json_files = sorted(subdir.glob("*.json"))
    if not json_files:
        return None

    candidates = []
    for jp in json_files:
        Y, X = parse_tile_origin(jp.stem)
        if Y is None:
            print(f"    ! cannot parse origin from {jp.name}, skipping")
            continue
        with open(jp) as f:
            tile_data = json.load(f)
        for shape in tile_data.get("shapes", []):
            pts = np.array(shape["points"], dtype=np.float64) + np.array([X, Y])
            candidates.append({
                "label":      shape.get("label", ""),
                "shape_type": shape.get("shape_type", "polygon"),
                "group_id":   shape.get("group_id"),
                "flags":      shape.get("flags", {}),
                "points":     pts,
                "area":       polygon_area(pts),
            })

    n_before = len(candidates)
    merged = nms_polygons(candidates, IOU_THRESHOLD)
    print(f"  {subdir.name}: {len(json_files)} tile JSONs, {n_before} -> {len(merged)} shapes")

    img = cv2.imread(str(orig_image_path))
    if img is None:
        print(f"    ! failed to read original {orig_image_path}")
        return None
    H, W = img.shape[:2]

    return {
        "version": "0.5.0",
        "flags": {},
        "shapes": [
            {
                "label":      s["label"],
                "points":     s["points"].tolist(),
                "group_id":   s["group_id"],
                "shape_type": s["shape_type"],
                "flags":      s["flags"],
            }
            for s in merged
        ],
        "imagePath":   orig_image_path.name,
        "imageData":   None,
        "imageHeight": H,
        "imageWidth":  W,
    }


def main():
    tiles_root = PROJECT_ROOT / TILES_DIR
    orig_root  = PROJECT_ROOT / ORIG_IMAGES_DIR
    assert tiles_root.exists(), f"Not found: {tiles_root}"
    assert orig_root.exists(),  f"Not found: {orig_root}"

    out_root = orig_root if WRITE_NEXT_TO_ORIG else PROJECT_ROOT / OUT_DIR
    out_root.mkdir(parents=True, exist_ok=True)

    subdirs = sorted([p for p in tiles_root.iterdir() if p.is_dir()])
    print(f"Found {len(subdirs)} tile subdirs in {tiles_root}\n")

    for subdir in subdirs:
        # Find the matching original image by stem
        orig_match = [p for p in orig_root.iterdir()
                      if p.stem == subdir.name and p.suffix.lower() in IMG_EXTS]
        if not orig_match:
            print(f"  ! no original image for {subdir.name}")
            continue
        orig_image_path = orig_match[0]

        merged = merge_image(subdir, orig_image_path)
        if merged is None:
            continue

        out_json = out_root / f"{subdir.name}.json"
        if out_json.exists() and not OVERWRITE:
            print(f"    skip (exists): {out_json}")
            continue
        with open(out_json, "w") as f:
            json.dump(merged, f, indent=2)
        print(f"    -> {out_json}")


if __name__ == "__main__":
    main()
