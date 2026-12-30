# 真实样本库
本包没有原始照片。运行 `python src/build_examples.py --images "D:\\path\\images"` 后会从真实实验图像裁剪单果样本，在 `examples/local` 生成图像和带标签、原始文件名、果实编号、时间、数据子集的 manifest.csv。每类优先选不同候选果实；样本是人工标签代表图像，不代表模型性能。请检查图片再展示或公开。该目录默认不纳入 Git。
