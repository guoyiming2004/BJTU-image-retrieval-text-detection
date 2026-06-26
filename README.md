# 实验2：基于交大视觉印象数据集的图像检索与文本检测

本项目为“计算机视觉基础”课程实验 2 的提交版仓库，包含图像检索、文本检测、结果评测、可视化展示，以及用于复现实验的脚本、配置和结果文件。

## 1. 项目内容

- `repro/`
  复现实验的主要脚本、配置和结果文件。
- `third_party/`
  实验依赖的开源项目源码副本：
  - `dinov2-main`
  - `mmocr-main`

## 2. 实验方法

- 图像检索：`DINOv2`
- 文本检测：`MMOCR / DBNet`
- 检索评测指标：`P@20`、`P@40`、`P@60`
- 检测展示方式：每类 landmark 选 2 组“检索-检测”联动结果，共 24 组可视化

## 3. 数据集说明

本实验使用课程提供的“交大视觉印象数据集 2026”。由于数据集为课程实验数据，本仓库**不直接包含原始数据集**。复现实验时，请将数据集解压到仓库根目录下，并保持如下结构：

```text
交大视觉印象数据集2026/
├─ image_retrieval/
│  ├─ base/
│  └─ query/
└─ object_detection/
   └─ data/
```

## 4. 环境说明

本实验在 Python 3.10 环境下完成。文本检测部分依赖 `MMOCR 1.0.1`、`MMCV`、`MMEngine`、`MMDetection`；检索部分依赖 `PyTorch`、`torchvision`、`Pillow`、`opencv-python` 等。

可参考：

- `repro/requirements-mmocr-dbnet.txt`
- `repro/README.md`

## 5. 运行方法

### 5.1 生成检索清单

```bash
python3 repro/scripts/prepare_retrieval_manifest.py
```

### 5.2 运行 DINOv2 检索

```bash
python3 repro/scripts/run_dinov2_retrieval.py \
  --model-name dinov2_vits14 \
  --image-size 224 \
  --batch-size 4 \
  --topk 60 \
  --device cpu
```

### 5.3 计算检索指标

```bash
python3 repro/scripts/eval_retrieval.py \
  --results repro/artifacts/retrieval/dinov2_vits14_top60_results.json
```

### 5.4 绘制 P@K 曲线

```bash
python3 repro/scripts/plot_pk_curves.py \
  --results repro/artifacts/retrieval/dinov2_vits14_top60_results.json \
  --outdir repro/artifacts/pk_curves
```

### 5.5 转换检测标注

```bash
python3 repro/scripts/labelme_to_mmocr.py
```

### 5.6 训练 DBNet

```bash
bash repro/scripts/run_mmocr_dbnet_train.sh
```

### 5.7 生成检索-检测联动展示

```bash
python3 repro/scripts/build_retrieval_detection_showcase_dbnet.py \
  --det-weights repro/artifacts/mmocr_dbnet_1epoch_full/best_icdar_hmean_epoch_1.pth \
  --results repro/artifacts/retrieval/dinov2_vits14_top60_results.json \
  --outdir repro/artifacts/showcase_dinov2_dbnet
```

## 6. 主要实验结果

- 检索结果：
  - `P@20 = 0.928148`
  - `P@40 = 0.892778`
  - `P@60 = 0.863951`
- 检测训练：
  - `icdar/hmean = 0.4107`
- 可视化结果：
  - 12 类 `P@K` 曲线
  - 24 组“检索-检测”联动展示图

## 7. 演示视频

最终实验产出已包含在仓库 `repro/artifacts/` 中。演示视频单独存放于百度网盘：

- https://pan.baidu.com/s/11IBJN-f8-j4fmXBCQOnx9w?pwd=bjtu 提取码: bjtu

## 8. 参考开源项目

- DINOv2: [https://github.com/facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
- MMOCR: [https://github.com/open-mmlab/mmocr](https://github.com/open-mmlab/mmocr)

## 9. 说明

本仓库中的 `third_party/` 用于保留实验依赖的开源项目源码副本，保证目录结构与实验脚本一致，便于课程作业复现。仓库中的其余内容主要包括课程数据适配、复现实验脚本、评测与可视化结果，以及实验报告源码。
