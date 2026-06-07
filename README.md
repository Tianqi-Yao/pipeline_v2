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

# 2. MMDetection (mmcv 需要源码编译 — torch 2.10/cu128 无预编译 wheel)
conda env create -f envs/mmdetection.yml
conda activate mmdet
mim install "mmengine>=0.10.0"
mim install "mmcv>=2.0.0"   # 或 pip install "mmcv>=2.0.0" --no-binary mmcv

# 3. Detectron2
conda env create -f envs/detectron2.yml
# env 名: det2
```

## wandb (一次性)

```bash
wandb login                  # 任一 env 里跑一次即可，凭据存到 ~/.netrc

conda activate yolo-seg
yolo settings wandb=True     # 启用 Ultralytics 的 wandb callback (默认是 False)
                             # 写入 ~/.config/Ultralytics/settings.yaml
```

**关于 Ultralytics + wandb**: ultralytics 不会和你的 `wandb.init()` 冲突 — 它的 callback 看到 `wb.run` 已存在就复用 (用我们脚本里的 `WANDB_PROJECT` / `NAME`)。但前提是 `SETTINGS["wandb"] is True`，否则整个 callback 模块在 import 时就被禁用了 — 不管 `wandb.init()` 怎么调，都不会 log Ultralytics 的 metric/PR 曲线。

脚本顶部用 `USE_WANDB = False` 关闭。三个项目分别用 `pipeline_v2-{ultralytics,mmdetection,detectron2}`，可在脚本顶部改 `WANDB_PROJECT` / `WANDB_ENTITY`。

## 训练

**Ultralytics**: 实验定义在 YAML，单/多 run 都走 `sweep_ultralytics.py`。

```bash
conda activate yolo-seg

# 1. 编辑/复制实验清单 (configs/ultralytics/<name>.yaml)
#    模板: configs/ultralytics/single.yaml (1 run)
#         configs/ultralytics/sweep01.yaml (多 run grid)

# 2. 改脚本顶部的 SWEEP_CONFIG 指向你的 yaml，然后跑
python scripts/sweep_ultralytics.py
```

**MMDetection / Detectron2** 仍走脚本顶部超参数块 (尚未迁移到 YAML):

```bash
conda activate mmdet    && python scripts/train_mmdet.py
conda activate det2     && python scripts/train_detectron2.py
```

输出统一在 `outputs/<framework>/<run_name>/`。`sweep_ultralytics.py` 默认 `SKIP_DONE=True` — 已存在的 run 跳过，崩了重跑能续。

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
