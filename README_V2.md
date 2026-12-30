# Bayberry-LingBot 科研应用平台 V2.0

本次是软件平台升级，并包含一个真实训练的岭回归分级对照实验。原 V1.0/V1.1 LingBot 多任务网络及预测头保持不变。尚未证明新算法能稳定提高跨果实泛化性能。

## Windows / VS Code（已有环境无需重装）
1. 备份现有 D:\Bayberry 工程。将升级包中同名文件夹/文件合并覆盖至该根目录（不是再套一层）。保留 `.venv`、`images`、`weights`、`data` 和 `runs`。
2. VS Code 打开该根目录，关闭正在运行的旧服务（终端 Ctrl+C）。
3. 原图已放在根目录 images 时：` .\run_windows.bat `。如果原图在其他地方：` .\.venv\Scripts\python.exe bayberry_app/app.py --images "D:\你的原始图片文件夹" `。浏览器 http://127.0.0.1:8765，点击“真实样本图库 / 独立测试”。
4. 图库顶部显示文件名匹配数；应为 B01 1415、B02 457。若图像损坏、方向不符或尺寸与训练时不同，会拒绝原框展示。路径匹配成功并不证明图像内容一致。图库展示的是原图裁剪，不是生成图片。按批次、人工等级、缺陷、果实ID、子集、误判筛选。可回到原帧和时序轨迹，也可调用本地模型对同一ROI重新推理（不是读取缓存）。
5. 独立推理：` .\.venv\Scripts\python.exe predict.py --sample B01 0 B01_F01 --mode v11 --out runs/sample_test `，若原图不在默认位置加 `--images "实际路径"`。frame 为从 0 开始。新单果图像：` .\.venv\Scripts\python.exe predict.py --image "D:\test.jpg" --out runs/new_test `，整张图必须只有一个果实且尽量紧密裁剪；多果用 `--box 0.1 0.1 0.4 0.5` 重复传参。默认 V1.0；`--mode v11` 为探索性B01校准。输出 JSON/CSV 和带框图片。仍需手动框选，并非自动检测模型。
6. 生成真实样本资源：` .\.venv\Scripts\python.exe src/build_examples.py `，或加 `--images "实际路径"`；输出 `examples/local`。图像不随本包发布。每类最多3个不同候选果实（不足则少于3个）。
7. 岭回归对照复现：` .\.venv\Scripts\python.exe src/experiment_ridge.py --features "原工程\runs\lingbot_resized_b02\features.pt" `。仅使用六个训练果实的留一果实交叉验证选择 alpha；结果保存在 results/ridge，模型未替换网页默认模型。已有测试数据曾用于研究比较，非全新独立测试。

新电脑使用完整工程，建议短路径 D:\Bayberry；运行 setup_windows.bat gpu 或 cpu，再提供原图（可选）。原骨干权重可复制，无需重复下载。不要公开未授权图像、权重及数据；本地服务仅用于可信网络。

## 结构
- `bayberry_app/`：网页、图像库、模型接口及真实预测数据
- `predict.py`：不依赖网页的真实图像推理
- `src/build_examples.py`：真实样本导出
- `src/experiment_ridge.py`：分级对照实验
- `models/`、`configs/`：模型入口及配置说明
- `results/ridge/`：本次实际训练对照结果（含可重建的权重）
- `docs/`：原有成果网页；发布静态页不等于部署推理服务

## 质量限制
当前内部测试仅两个候选独立果实；B02全部为等外且320×180。冷害仅预测人工标注的相关外观表型。霉变、软烂不可靠。V1.1在B01内部准确率61.38%，B02等外召回43.20%；V1.0对应41.48%和62.19%。本次新增岭回归分级对照对应51.59%和69.39%，故不替换默认多任务模型。不能把这些结果当作商业分选精度或安全判定。
