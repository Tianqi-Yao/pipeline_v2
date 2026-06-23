"""Drop near-duplicate images from a continuous capture sequence.

dHash (difference hash) + Hamming distance + greedy keep-first walk.
For each image in filename order, compute an 8x8 = 64-bit dHash; keep it only
if its min Hamming distance to all already-kept hashes exceeds HAMMING_THRESHOLD.

dHash is computed with cv2.resize + numpy — no PIL, no extra deps.

Tuning HAMMING_THRESHOLD (64-bit budget):
    < 5     near-identical (sensor noise, tiny shake)
    5-10    minor change (insect moves a bit; small lighting shift)
    10-15   noticeable change (an insect lands / leaves)
    > 15    probably different scene / lighting

Usage:
    conda activate yolo-seg
    python scripts/00_preprocess/dedup_images.py
"""
from pathlib import Path
import shutil

import rootutils
import cv2
import numpy as np

# ============================================================
# Hyperparameters
# ============================================================
SRC_DIR           = "data/ElderFarm2_0820-0911"
DST_DIR           = "data/ElderFarm2_0820-0911_dedup"
HASH_SIZE         = 8                       # dhash bits = HASH_SIZE * HASH_SIZE
HAMMING_THRESHOLD = 8                       # keep if min Hamming dist to kept > this. 5= almost same, 8=default, 12-15= probably different, 20+= almost certainly different
MODE              = "copy"                  # "copy" | "symlink"
IMG_EXTS          = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
VERBOSE           = True                    # print drop reasons (similar-to which kept)
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)
SRC = PROJECT_ROOT / SRC_DIR
DST = PROJECT_ROOT / DST_DIR


def dhash(img: np.ndarray, hash_size: int = HASH_SIZE) -> np.ndarray:
    """Compute dHash. Returns a flat bool array of size hash_size*hash_size."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # (hash_size+1) cols -> hash_size column-wise diffs per row
    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def main():
    assert SRC.exists(), f"Source not found: {SRC}"
    if DST.exists():
        print(f"Removing existing {DST}")
        shutil.rmtree(DST)
    DST.mkdir(parents=True)

    imgs = sorted([p for p in SRC.iterdir() if p.suffix.lower() in IMG_EXTS])
    print(f"{len(imgs)} source images\n")

    kept_paths: list[Path] = []
    kept_hashes: list[np.ndarray] = []
    dropped = 0

    for img_path in imgs:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  ! failed to read {img_path.name}")
            continue
        h = dhash(img)

        # Find nearest kept hash
        min_dist = 10**9
        nearest = None
        for kp, kh in zip(kept_paths, kept_hashes):
            d = hamming(h, kh)
            if d < min_dist:
                min_dist = d
                nearest = kp
            if d <= HAMMING_THRESHOLD:
                break  # already a duplicate; no need to check rest

        if min_dist > HAMMING_THRESHOLD:
            kept_paths.append(img_path)
            kept_hashes.append(h)
            if VERBOSE:
                print(f"  KEEP {img_path.name}  (min dist to kept = {min_dist if nearest else '-'})")
        else:
            dropped += 1
            if VERBOSE:
                print(f"  drop {img_path.name}  ~ {nearest.name}  (dist={min_dist})")

    # Materialize kept images in DST
    for p in kept_paths:
        dst_path = DST / p.name
        if MODE == "copy":
            shutil.copy2(p, dst_path)
        elif MODE == "symlink":
            dst_path.symlink_to(p.resolve())
        else:
            raise ValueError(f"Unknown MODE: {MODE}")

    print(f"\nKept {len(kept_paths)} / {len(imgs)} images (dropped {dropped})")
    print(f"Output: {DST}  [{MODE}]")


if __name__ == "__main__":
    main()
