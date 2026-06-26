# 实验2复现说明

本目录提供“交大视觉印象数据集”实验 2 的复现脚本、配置文件与结果文件，覆盖以下内容：

1. 图像检索清单构建
2. `DINOv2` 检索与 `P@20 / P@40 / P@60` 评测
3. 各类别 `P@K` 曲线绘制
4. LabelMe 标注转换
5. `MMOCR / DBNet` 训练与验证
6. 检索-检测联动可视化

## 1. 目录结构

- `scripts/`
  复现脚本入口
- `configs/mmocr/`
  `DBNet` 训练配置
- `artifacts/`
  检索、检测、曲线与联动展示结果
- `checkpoints/`
  训练所需缓存权重

## 2. 开源依赖

- 检索模型：`third_party/dinov2-main`
- 检测框架：`third_party/mmocr-main`

最终提交版本采用：

1. 检索：`DINOv2`
2. 文本检测：真实训练后的 `MMOCR / DBNet`

## 3. 环境说明

检索部分基于 Python 3.10、PyTorch、torchvision、numpy、Pillow 和 OpenCV。

文本检测部分基于独立环境运行，关键依赖版本记录在：

- `requirements-mmocr-dbnet.txt`

其中包含：

- `torch 2.2.2`
- `torchvision 0.17.2`
- `mmengine 0.10.7`
- `mmcv 2.1.0`
- `mmdet 3.3.0`

## 4. 主要脚本

- `scripts/prepare_retrieval_manifest.py`
  生成 `base/query` 检索清单
- `scripts/run_dinov2_retrieval.py`
  运行最终采用的 `DINOv2` 检索流程
- `scripts/run_opencv_bow_retrieval.py`
  传统 `SIFT + BoVW` 检索基线，用于对照
- `scripts/eval_retrieval.py`
  计算 `P@20 / P@40 / P@60`
- `scripts/plot_pk_curves.py`
  绘制各类别 `P@K` 曲线
- `scripts/labelme_to_mmocr.py`
  将 LabelMe 标注转换为 MMOCR 可读格式
- `scripts/smoke_test_mmocr_dbnet.py`
  对 `MMOCR / DBNet` 环境与配置进行最小验证
- `scripts/run_mmocr_dbnet_train.sh`
  `DBNet` 训练入口
- `scripts/build_retrieval_detection_showcase.py`
  早期联动展示脚本
- `scripts/build_retrieval_detection_showcase_dbnet.py`
  最终 `DINOv2 + DBNet` 联动展示脚本

## 5. 关键结果

### 5.1 检索数据统计

结果文件：

- `artifacts/retrieval/base_manifest.json`
- `artifacts/retrieval/query_manifest.json`
- `artifacts/retrieval/retrieval_stats.json`

统计结果：

- `base` 图像数：`7728`
- `query` 图像数：`135`
- 实际检索时过滤坏图 `1` 张
- 最终有效 `base` 图像数：`7727`

### 5.2 检索评测结果

结果文件：

- `artifacts/retrieval/dinov2_vits14_top60_results.json`
- `artifacts/retrieval/dinov2_vits14_top60_results_eval.json`

总体指标：

- `P@20 = 0.928148`
- `P@40 = 0.892778`
- `P@60 = 0.863951`

### 5.3 P@K 曲线

输出目录：

- `artifacts/pk_curves`

其中包含：

- `all_pk_curves.png`
- 12 个类别单独曲线图
- `pk_curves_summary.json`

### 5.4 文本检测数据划分

结果文件：

- `../交大视觉印象数据集2026/object_detection/textdet_train.json`
- `../交大视觉印象数据集2026/object_detection/textdet_val.json`
- `../交大视觉印象数据集2026/object_detection/textdet_test.json`
- `artifacts/textdet/textdet_split_summary.json`

划分结果：

- 总数：`1494`
- 训练集：`1192`
- 验证集：`144`
- 测试集：`158`

### 5.5 检索-检测联动展示

输出目录：

- `artifacts/showcase_dinov2_dbnet`

最终提交版本使用：

- `artifacts/showcase_dinov2_dbnet`

其中包含：

- 12 个 landmark
- 每类 2 组联动结果
- 共 `24` 张展示图
- `dbnet_predictions.json`
- `showcase_summary.json`

演示视频未随仓库打包，单独存放于百度网盘；仓库内保留最终联动展示图与结果摘要文件，便于直接查看实验结果。

## 6. 最小复现顺序

### 6.1 生成检索清单

```bash
python3 repro/scripts/prepare_retrieval_manifest.py
```

### 6.2 运行 DINOv2 检索

```bash
python3 repro/scripts/run_dinov2_retrieval.py \
  --model-name dinov2_vits14 \
  --image-size 224 \
  --batch-size 4 \
  --topk 60 \
  --device cpu
```

### 6.3 计算检索指标

```bash
python3 repro/scripts/eval_retrieval.py \
  --results repro/artifacts/retrieval/dinov2_vits14_top60_results.json
```

### 6.4 绘制 P@K 曲线

```bash
python3 repro/scripts/plot_pk_curves.py \
  --results repro/artifacts/retrieval/dinov2_vits14_top60_results.json \
  --outdir repro/artifacts/pk_curves
```

### 6.5 转换检测标注

```bash
python3 repro/scripts/labelme_to_mmocr.py
```

### 6.6 训练 DBNet

```bash
bash repro/scripts/run_mmocr_dbnet_train.sh
```

### 6.7 生成联动展示图

```bash
python3 repro/scripts/build_retrieval_detection_showcase_dbnet.py \
  --det-weights repro/artifacts/mmocr_dbnet_1epoch_full/best_icdar_hmean_epoch_1.pth \
  --results repro/artifacts/retrieval/dinov2_vits14_top60_results.json \
  --outdir repro/artifacts/showcase_dinov2_dbnet
```

## 7. 当前结论

当前版本已经完成以下内容：

1. `DINOv2` 检索评测与 `P@20 / P@40 / P@60` 统计
2. 12 类 `P@K` 曲线绘制
3. `MMOCR / DBNet` 数据转换、训练验证与结果输出
4. 24 组“检索-检测”联动展示图
