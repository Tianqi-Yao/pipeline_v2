"""Export trained Ultralytics .pt to X-AnyLabeling-compatible ONNX + YAML.

Usage:
    conda activate yolo-seg
    python scripts/export_xanylabeling.py

Outputs land in outputs/xanylabeling/<NAME>/:
    <NAME>.onnx   - the model
    <NAME>.yaml   - X-AnyLabeling config; in the app: Load Custom Model -> pick this

X-AnyLabeling model type strings (set XAL_TYPE accordingly):
    yolov5_seg, yolov8_seg, yolo11_seg, yolo12_seg, ...
"""
from pathlib import Path
import shutil

import yaml
from ultralytics import YOLO

# ============================================================
# Hyperparameters
# ============================================================
PT_PATH        = "outputs/ultralytics/exp01_tiled/weights/best.pt"
DATA_YAML      = "data/SWD_64mp_v1/data.yaml"     # used to pull class names
IMGSZ          = 640
NAME           = "insect-yolo11n-seg"
XAL_TYPE       = "yolo11_seg"                      # X-AnyLabeling parser type
CONF_THRESHOLD = 0.25
NMS_THRESHOLD  = 0.45
DYNAMIC        = False                             # X-AnyLabeling 读不了符号维度, 必须 False
SIMPLIFY       = True
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs" / "xanylabeling" / NAME


def main():
    pt_abs = PROJECT_ROOT / PT_PATH
    assert pt_abs.exists(), f"Checkpoint not found: {pt_abs}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Export .pt -> .onnx (Ultralytics writes it next to the .pt)
    model = YOLO(str(pt_abs))
    onnx_src = Path(model.export(
        format="onnx",
        imgsz=IMGSZ,
        dynamic=DYNAMIC,
        simplify=SIMPLIFY,
    ))
    onnx_dst = OUT_DIR / f"{NAME}.onnx"
    shutil.move(str(onnx_src), str(onnx_dst))

    # 2. Read class names from data.yaml
    with open(PROJECT_ROOT / DATA_YAML) as f:
        data_cfg = yaml.safe_load(f)
    names = data_cfg["names"]
    classes = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    # 3. Write X-AnyLabeling config (model_path is relative -> .yaml + .onnx travel together)
    xal_cfg = {
        "type": XAL_TYPE,
        "name": NAME,
        "display_name": NAME,
        "model_path": f"{NAME}.onnx",
        "iou_threshold": NMS_THRESHOLD,
        "conf_threshold": CONF_THRESHOLD,
        "classes": classes,
    }
    yaml_dst = OUT_DIR / f"{NAME}.yaml"
    with open(yaml_dst, "w") as f:
        yaml.safe_dump(xal_cfg, f, sort_keys=False, allow_unicode=True)

    print(f"\nExported to: {OUT_DIR}")
    print(f"  - {onnx_dst.name}")
    print(f"  - {yaml_dst.name}")
    print(f"\nIn X-AnyLabeling: Model -> Load Custom Model -> pick {yaml_dst.name}")


if __name__ == "__main__":
    main()
