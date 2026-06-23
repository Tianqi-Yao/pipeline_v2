"""HSV value-channel brightness inversion over a whole directory.

For every image in SRC_DIR, invert the HSV value channel (V' = 255 - V) — this
flips light <-> dark while keeping hue / saturation (colors stay the same) — and
write the result to DST_DIR.

Usage:
    conda activate yolo-seg
    python scripts/00_preprocess/brightness_invert.py
"""
import rootutils
import cv2

# ============================================================
# Hyperparameters
# ============================================================
SRC_DIR      = "data/01_GT/v5_annotated _data_7_folder_ElderFarm2_0820-0911/yolo_format_split_tiled/images"
DST_DIR      = "data/01_GT/v5_annotated _data_7_folder_ElderFarm2_0820-0911/yolo_format_split_tiled/images"  # == SRC_DIR -> in-place overwrite
SUFFIX       = ""                           # keep original filename (in-place; matches labels/)
IMG_EXTS     = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
RECURSIVE    = True                         # descend into train/ and val/
JPEG_QUALITY = 95
# ============================================================

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".git", pythonpath=False)
SRC = PROJECT_ROOT / SRC_DIR
DST = PROJECT_ROOT / DST_DIR


def invert_hsv(img):
    """Invert only the HSV value channel (V' = 255 - V). Keeps hue / saturation."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = 255 - hsv[:, :, 2]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def main():
    assert SRC.exists(), f"Source dir not found: {SRC}"
    files = SRC.rglob("*") if RECURSIVE else SRC.iterdir()
    imgs = sorted(p for p in files if p.is_file() and p.suffix.lower() in IMG_EXTS)
    assert imgs, f"No images found in {SRC}"

    n_ok = 0
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            print(f"skip (unreadable): {p.relative_to(PROJECT_ROOT)}")
            continue
        dst = DST / p.relative_to(SRC).parent / f"{p.stem}{SUFFIX}{p.suffix}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if dst.suffix.lower() in (".jpg", ".jpeg") else []
        cv2.imwrite(str(dst), invert_hsv(img), params)
        n_ok += 1

    print(f"done: {n_ok}/{len(imgs)} images -> {DST.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
