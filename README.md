# BerryVision v1.0.0

**Dynamic quality grading of Chinese bayberry using visual features and elapsed-time reference fusion**  
**杨梅动态外观品质识别与分级模型**

[Project website / 项目主页](https://berryvision-bayberry-lab.upbeatbuffalo1024.chatgpt.site) · [Latest model / 最新模型](BerryVision/) · [User guide / 使用说明](BerryVision/README.md) · [Offline results / 离线展示](BerryVision/results/index.html) · [Historical archive / 历史版本](https://github.com/kakarottoch/bayberry/tree/archive/pre-berryvision-homepage)

## Overview / 项目简介

BerryVision integrates frozen LingBot-Vision ViT-S/16 image representations with elapsed-time reference voting to classify Chinese bayberry into four appearance-quality grades: premium, first, second and out-of-grade. It includes fitted model parameters, de-identified labels, reference features, evaluation code and a local multi-fruit recognition application.

本项目融合视觉基础模型与采后相对时间信息，实现杨梅特级、一级、二级及等外级四级外观品质识别，支持历史时序回放、新图像识别、电脑摄像头及可信局域网手机拍照。公开特征与参数可用于复算实验结果，无需原始照片或 GPU。

## Model architecture / 模型架构

```mermaid
flowchart TD
 A[Fruit image / ROI] --> B[Frozen LingBot-Vision ViT-S/16]
 B --> C[384-D mean-pooled features and L2 normalization]
 C --> D[Ridge visual classifier]
 C --> E[Similarity-weighted reference voting]
 T[Elapsed time] --> E
 E --> F[Visual out-of-grade override]
 D --> F
 F --> G[Four-grade prediction and review flag]
 D --> H[Visual-only mode: review required]
```

The reference voting uses a ±3 h window and visual similarity. A visual out-of-grade override and disagreement/confidence review rule support cautious interpretation. Auxiliary defect estimates are reference-derived, not independently validated safety measurements.

## Main results / 主要结果

One acquisition batch (B01), nine fruit-position trajectories, 1,415 frames at approximately ten-minute intervals, 12,735 correlated fruit observations. Nested leave-one-position-out evaluation uses eight remaining positions for inner model selection.

| Input / Method | Accuracy | Macro-F1 |
|---|---:|---:|
| Image only | 67.15% | 65.45% |
| Elapsed time only | 77.71% | 76.81% |
| **BerryVision fusion (nested)** | **85.64%** | **85.28%** |
| Fusion without visual override | 82.03% | 82.02% |
| Fusion excluding same-frame references | 85.55% | 85.20% |

Primary fused result: 10,906 / 12,735 correct; quadratic weighted kappa 0.9065; grade MAE 0.1438. The accepted subset contains 7,938 observations (62.33% coverage), with 93.97% accuracy; the remaining 4,797 are flagged for review. This is not overall accuracy.

Across 252 overlapping matched assignments, mean accuracy was 84.36% versus 57.17% for the archived baseline; 240 assignments improved. These comparisons reuse observations and are not independent external tests.

[Detailed metrics](BerryVision/summary.json) · [Evaluation evidence](BerryVision/evaluation/)

## Quick start / 快速运行

Python 3.11 or 3.12. Run from the BerryVision directory:

```bash
git clone https://github.com/kakarottoch/bayberry.git
cd bayberry/BerryVision
python -m pip install -r requirements.txt
python verify.py
python reproduce.py --pairs
python server.py
```

The local application opens on the loopback interface. For Windows, use [Setup.bat](BerryVision/Setup.bat) and [Start.bat](BerryVision/Start.bat). Historical inference: `python predict.py --frame 539`. Static results can be viewed locally by opening `results/index.html`.

### New images / 新图像识别

```bash
python -m pip install -r vision-requirements.txt
python -m pip install --no-deps https://github.com/robbyant/lingbot-vision/archive/refs/heads/main.zip
python get_weights.py
python predict.py --image fruit.jpg
```

Alternatively use `SetupVision.bat` on Windows. Add `--hour 36` only when elapsed time is known and comparable. The local application supports multiple fruit candidates and manual ROI correction. Unknown time uses visual-only inference and requires review. Phone access is temporary, unencrypted HTTP on a trusted private LAN; do not expose it to the public internet. See the [full guide](BerryVision/README.md).

## Essential files / 核心文件

| Path | Purpose |
|---|---|
| [BerryVision/](BerryVision/) | Current release; primary entry point |
| [engine.py](BerryVision/engine.py), [features.py](BerryVision/features.py) | Model inference and feature processing |
| [reproduce.py](BerryVision/reproduce.py), [predict.py](BerryVision/predict.py) | Evaluation and command-line inference |
| [server.py](BerryVision/server.py), [vision.py](BerryVision/vision.py), [ui.js](BerryVision/ui.js), [detect.js](BerryVision/detect.js) | Local desktop/mobile application |
| [trained.npz](BerryVision/trained.npz), [folds.npz](BerryVision/folds.npz), [data/](BerryVision/data/) | Fitted parameters, fold models and reference feature bank |
| [evaluation/](BerryVision/evaluation/), [summary.json](BerryVision/summary.json) | Evaluation records and metrics |
| [DATA.md](BerryVision/DATA.md), [verify.py](BerryVision/verify.py) | Data documentation and integrity checks |
| [BerryFinal (archive)](https://github.com/kakarottoch/bayberry/tree/archive/pre-berryvision-homepage/Bayberry_Final/BerryFinal) | Earlier offline presentation and evidence |

## Data and reproducibility / 数据与复现

The public repository provides source code, fitted parameters, 384-dimensional features, de-identified labels and evaluation records. Original photographs, absolute collection dates, private local paths and third-party backbone checkpoints are not distributed as part of BerryVision. Obtain the backbone from [official code](https://github.com/robbyant/lingbot-vision) and [official checkpoint](https://huggingface.co/robbyant/lingbot-vision-vit-small). No additional open-source or data redistribution license has been assigned; third-party terms apply.

## Limitations / 研究局限

The observations come from one batch and are temporally correlated. Model design was explored on this batch; external batch generalization remains unverified. Reference observations may be later than the query in relative time, so this is grading rather than future forecasting. Automatic localization, new-image and camera performance remain unvalidated in the release environment. Appearance grades and auxiliary defect estimates do not establish food safety or measured shelf life.

## Historical versions / 历史版本

The original repository snapshot, earlier model descriptions, source files and historical experiments are preserved in the [archive branch](https://github.com/kakarottoch/bayberry/tree/archive/pre-berryvision-homepage). Earlier Bayberry-LingBot results are historical and should not be confused with the current BerryVision evaluation. The main branch is reserved for BerryVision; the archived branch retains the earlier application, training scripts, configurations, results and BerryFinal presentation together with their original paths.
