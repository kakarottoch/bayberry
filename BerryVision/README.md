# BerryVision v1.0.0 | Dynamic quality grading of Chinese bayberry

**研究项目主页 / Project**  
https://berryvision-bayberry-lab.upbeatbuffalo1024.chatgpt.site

本包提供杨梅外观品质四级分级的训练及推理源码、拟合参数、384 维图像特征、脱敏人工标签、逐果留出预测、252 组划分比较及多果识别应用。无需原图或 GPU 即可使用现有特征，复算模型验证结果。原始照片未公开。新照片需要单独获取第三方视觉骨干。

## Windows 使用步骤

1. 原 Bayberry-LingBot 用户将压缩包中的 BerryVision 文件夹解压到原工程根目录，和 .venv、weights 同级。双击 BerryVision 内的 Start.bat，复用原 Python 环境与权重，无需训练。保留命令窗口，结束时关闭。原工程不变。
2. 新电脑建议使用 Python 3.11，解压到短路径。在 BerryVision 内双击 Setup.bat 创建环境，完成后双击 Start.bat。页面的“九果示例”可以直接使用归档特征推理。双击 results/index.html 也可完全离线查看历史结果。
3. 使用新照片需额外的 PyTorch、lingbot_vision 和官方 ViT-S/16 权重。新电脑可运行 SetupVision.bat，联网安装并核对权重摘要，再双击 Start.bat。该步骤不用于历史复算。脚本会从官方主分支获取视觉代码，版本可能变化，下载失败或校验不符时不要替换为其他权重。
4. 电脑端可点击“打开摄像头”拍摄，或从文件选图。手机端需与电脑连接同一可信私人网络，电脑点击“手机扫码”，选择电脑所在的局域网 IPv4 地址，点击“生成二维码”。用手机系统相机扫码，在系统浏览器中点“手机拍照”或“选择照片”。如网络隔离，使用个人热点。未提供公网图片推理。
5. 推荐浅色背景、均匀光照、果实分开摆放。红紫色连通区域生成候选框，不能可靠分离接触、遮挡或颜色相近的物体。点错框删除，拖动补框，检查每框包含一颗完整果实。每张照片限制 24 颗，后台每批 4 颗。点击“识别全部果实”后可展开每颗结果或导出 CSV。
6. 图中所有果实共用一个时间值。仅在起点与采集条件可比时输入自首次采集起的小时数（0 至 235.68）。未知留空，纯视觉模式一律提示复核。相似参照的缺陷比例仅供辅助，不用于食品安全判断。
7. 临时二维码有效 30 分钟，重新生成会停用旧码。仅在可信网络中使用，HTTP 未加密，持码者可提交照片。程序不会把照片写入磁盘。使用后点“停止手机连接”，关闭命令窗口。不要公开临时码或把此服务映射到公网。

## Reproducibility

Use Python 3.11 or 3.12. Run the following commands in the extracted BerryVision directory. The last two commands are independent. The local web app opens on the loopback interface. The reproduction script does not change the supplied model files.

```sh
python -m pip install -r requirements.txt
python reproduce.py --pairs
python server.py
```

The software includes fitted classification coefficients and the complete 384-dimensional reference feature bank used by the final classifier. For a single historical frame, run `python predict.py --frame 539`. The nine predictions exclude the target slot's entire trajectory from training and reference voting. To use a new single-fruit crop, install the extra dependencies in a separate environment or use SetupVision.bat.

```sh
python -m pip install -r vision-requirements.txt
python -m pip install --no-deps https://github.com/robbyant/lingbot-vision/archive/refs/heads/main.zip
python get_weights.py
python predict.py --image fruit.jpg
```

Add `--hour 36` only if the elapsed time is known and comparable. For multiple fruit, use the web app. No original photographs, camera streams, absolute collection dates, local user paths or third-party checkpoints are distributed. Windows, camera hardware and new-image inference were not validated in the release environment.

## Result and limitations

The nine position-derived trajectories are from **one acquisition batch** at roughly ten-minute intervals. The 12,735 observations are correlated measurements, not independent biological replicates. Each outer fold holds out one whole fruit position. The remaining eight positions are used for inner leave-one-position-out selection. The model combines a ridge classifier with similarity-weighted reference voting in a ±3 h window and a visual out-of-grade override. Elapsed time is measured from the first capture. Archived training references may be later than the query in relative time. This is grading, not future forecasting.

| Input | Accuracy |
| --- | ---: |
| Single image | 67.15% |
| Elapsed time | 77.71% |
| Image and elapsed time | 85.64% |

The fused model classified 10,906 of 12,735 observations correctly. Pooled macro-F1 was 85.28%. The additional 252 overlapping assignments yielded mean accuracy of 84.36% compared with 57.17% for the archived baseline. The 252 runs reuse observations. Model design was explored on this same batch. External validity, phone-camera performance and automatic localization accuracy remain unmeasured.

## Files and availability

- `DATA.md` documents array order, labels, quality control and model files.
- `engine.py`, `features.py`, `reproduce.py` implement inference, feature voting and evaluation. `server.py`, `vision.py`, `ui.js` and `detect.js` implement desktop and mobile operation. `predict.py` is a command-line entry point.
- `trained.npz`, `folds.npz` and `data/mean384.npz` together supply the fitted parameters and reference features. `evaluation/` contains held-out predictions and matched comparisons.
- `python verify.py` verifies the SHA-256 checksums for this release. The QR library attribution is in NOTICE.txt.
- Official backbone code: https://github.com/robbyant/lingbot-vision
- Official checkpoint: https://huggingface.co/robbyant/lingbot-vision-vit-small

Public access is provided for inspection and reproducibility. No additional open-source or data redistribution license has been assigned by the authors. Third-party components remain subject to their own terms.
