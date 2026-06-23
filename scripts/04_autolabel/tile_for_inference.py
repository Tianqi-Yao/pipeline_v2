"""Tile raw (unlabeled) images for downstream inference / X-AnyLabeling.

X-AnyLabeling doesn't support SAHI-style sliced inference. Workaround: slice
the big image yourself into the same tile grid the model was trained on
(usually 640x640 with 20% overlap), import the tiles into X-AnyLabeling, and
run prediction tile-by-tile.

Tile filenames encode their pixel origin: `<orig_stem>_y<Y>_x<X>.jpg`
This lets a future script merge predictions back to the original image's
coordinate frame (origin (X, Y) + tile size = global position).

Usage:
    conda activate yolo-seg
    python scripts/04_autolabel/tile_for_inference.py
"""
from pathlib import Path
import shutil

import rootutils
import cv2

# ============================================================
# Hyperparameters
# ============================================================
SRC_DIR        = "data/ElderFarm2_0820-0911_dedup"          # flat dir of raw images (jpg/png/tif)
DST_DIR        = "data/ElderFarm2_0820-0911_dedup_tiled"    # output (flat dir of tiles)
TILE_SIZE      = 2560
STRIDE         = int(TILE_SIZE - TILE_SIZE * 0.20)    # 128 px overlap (20%)
IMG_EXTS       = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
JPEG_QUALITY   = 95
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)
SRC = PROJECT_ROOT / SRC_DIR
DST = PROJECT_ROOT / DST_DIR


def tile_positions(img_size: int, tile: int, stride: int) -> list[int]:
    """Tile origins so the LAST tile ends exactly at img_size (snap-back)."""
    if img_size <= tile:
        return [0]
    pos = list(range(0, img_size - tile + 1, stride))
    if pos[-1] != img_size - tile:
        pos.append(img_size - tile)
    return pos


def process_image(img_path: Path) -> int:
    """Tile a single image into its own subdirectory. Returns number of tiles."""
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  ! failed to read {img_path}")
        return 0
    H, W = img.shape[:2]

    xs = tile_positions(W, TILE_SIZE, STRIDE)
    ys = tile_positions(H, TILE_SIZE, STRIDE)
    stem = img_path.stem

    out_subdir = DST / stem
    out_subdir.mkdir(parents=True, exist_ok=True)

    n = 0
    for y0 in ys:
        for x0 in xs:
            tile = img[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE]
            out_path = out_subdir / f"{stem}_y{y0}_x{x0}.jpg"
            cv2.imwrite(str(out_path), tile, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            n += 1
    return n


def main():
    assert SRC.exists(), f"Source not found: {SRC}"
    if DST.exists():
        print(f"Removing existing {DST}")
        shutil.rmtree(DST)
    DST.mkdir(parents=True)

    imgs = sorted([p for p in SRC.iterdir() if p.suffix.lower() in IMG_EXTS])
    print(f"{len(imgs)} source images in {SRC}")

    total = 0
    for img_path in imgs:
        n = process_image(img_path)
        total += n
        print(f"  {img_path.name}: {n} tiles")
    print(f"\nTotal: {total} tiles written to {DST}")


if __name__ == "__main__":
    main()
