# pipeline_v2

Instance segmentation 研究项目。主线 YOLO，对比 baseline 用 MMDetection / Detectron2。
三个框架都是**源码安装**，可直接修改架构。

## 目录结构

```
pipeline_v2/
├── models/            # 三个框架源码 (源码可改, pip install -e .)
│   ├── ultralytics/
│   ├── mmdetection/
│   └── detectron2/
├── envs/              # Conda 环境 yaml (一框架一 env)
├── configs/           # 自定义训练配置
│   ├── ultralytics/   # *.yaml
│   ├── mmdetection/   # *.py (继承 mmdetection 自带 base)
│   └── detectron2/    # *.yaml
├── scripts/           # 训练 / 数据预处理入口
├── data/              # 数据集 (COCO 格式, gitignored)
├── outputs/           # checkpoints + logs (gitignored)
└── notebooks/         # 探索性分析
```

**关键原则:** 修改架构改 `models/`，调实验改 `configs/`，互不干扰。

## 一次性环境创建

```bash
# 1. Ultralytics (主线)
conda env create -f envs/ultralytics.yml
# env 名: yolo-seg

# 2. MMDetection
conda env create -f envs/mmdetection.yml
conda activate mmdet
mim install "mmengine>=0.10.0"
mim install "mmcv>=2.0.0,<2.2.0"

# 3. Detectron2
conda env create -f envs/detectron2.yml
# env 名: det2
```

## 训练

每个脚本顶部有 `Hyperparameters` 块 — 直接改变量，**不使用 argparse**。

```bash
# Ultralytics
conda activate yolo-seg
python scripts/train_ultralytics.py

# MMDetection
conda activate mmdet
python scripts/train_mmdet.py

# Detectron2
conda activate det2
python scripts/train_detectron2.py
```

输出统一在 `outputs/<framework>/<exp_name>/`。每次新实验改脚本顶部的 `NAME` 变量。

## 修改模型架构指引

- **Ultralytics**: 在 `models/ultralytics/ultralytics/nn/modules/` 新增 block，写 model yaml 引用
- **MMDetection**: 在 `models/mmdetection/projects/` 加新项目模块 (官方推荐), 避免改 `mmdet/` 主代码
- **Detectron2**: 在 `models/detectron2/projects/` 加新项目 或 fork

## 验证源码安装生效

```bash
conda activate yolo-seg
python -c "import ultralytics; print(ultralytics.__file__)"
# 应指向 pipeline_v2/models/ultralytics/...
```
