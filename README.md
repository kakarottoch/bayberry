# Bayberry-LingBot · B01 高分辨率专版

独立 VS Code 科研工程。仅包含第一批高分辨率数据（用户编号 B1–B9，即 B01_F01–B01_F09）。B10–B18（B02_F01–B02_F09）已排除出训练、验证、内部测试、图库、时序回放及缓存。原项目和待复核标注不改变。

## 实际训练

使用之前真实图像提取的冻结 LingBot-Vision ViT-S/16 特征缓存，按 task_id + region_id 逐一匹配12735条高分辨率单果记录。保持原有336×336 ROI预处理、768维 Mean+Max特征、256维共享MLP、有序分级头、六缺陷头、损失函数与原有划分；从随机初始化重新训练预测头25轮（seed 42, AdamW, lr .001, batch 128, CPU PyTorch 2.10.0）。最低验证损失在第24轮。未重新提取原图特征，未微调视觉骨干，未修订人工标签。仅用验证果实重新选择等级边界及缺陷阈值。

| 子集 | 果实数 | 观测数 | 原始决策准确率 | 验证校准准确率 |
|---|---:|---:|---:|---:|
| train | 6 | 8490 | 72.67% | 88.95% |
| val | 1 | 1415 | 53.99% | 82.54% |
| internal_test | 2 | 2830 | 45.30% | 60.42% |

旧版校准准确率61.38%，新版本略低0.95个百分点（以未四舍五入数字计算）；B02原先本来就不参与训练/验证，不能声称删除低分辨率组提高了准确率。新校准内部测试Macro-F1 60.09%，缺陷Macro-F1 64.83%。同批次连续观测并非独立生物学样本；此前测试组已被反复用于探索性比较。需要新批次确认。霉变及软烂不可靠；冷害为疑似相关视觉表型。BQI不是实测品质、货架期或安全结论。

## 在现有电脑覆盖软件（保留原模型备份）

先停止旧服务（Ctrl+C）。将本压缩包解压到独立目录；不要直接解压进旧项目。打开新版目录的 PowerShell，执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\upgrade_existing.ps1 -Target 'D:\Bayberry'
```

若旧项目不在 D:\Bayberry，请改为实际根目录。脚本将被覆盖的文件/目录先移到旧工程下的 `_backup_before_B01_日期`，再复制新版；保留 `.venv`、`images`、`weights`、`runs` 和其他未替换内容。不要在旧服务运行时更新。覆盖完成后从 VS Code 打开原工程目录，执行 ` .\run_windows.bat `。旧实验结果只作为归档，不在新版页面加载。

## 新电脑独立使用

1. 解压至短英文路径（例如 D:\Bayberry）。安装 Python 3.11、VS Code、Python 扩展。
2. 在项目根目录运行 ` .\setup_windows.bat gpu `（兼容CUDA 12.8的NVIDIA GPU）或 ` .\setup_windows.bat cpu `。安装程序会获取并校验与训练一致的公开骨干权重；也可以提前复制 `weights/lingbot-vision-vit-small/model.pt`。原来已配置好环境的电脑不必重复安装。
3. 原始照片不在压缩包内。将原来的 images 文件夹复制到工程根目录，或者启动时指定路径：` .\run_windows.bat --images "D:\原始图片目录" `。可保留低分辨率照片在外部原图目录，新版只按高分辨率数据清单查找文件；同名图片必须唯一。原图读取会检查尺寸与EXIF方向。
4. 双击 `run_windows.bat` 或在终端执行它；浏览器访问 http://127.0.0.1:8765。VS Code F5 也可运行（选取当前工程的 .venv Python解释器）。
5. `run_lan_windows.bat` 为手机同一可信局域网访问模式，未配置公网认证/TLS，不得开放公网。

## 真实图库与独立推理

- 页面包含历史回放、真实样本图库、现场照片/摄像头检测、模型性能。仅人工ROI，无自动定位。默认显示验证集校准决策，亦可切换同一新预测头的原始决策。历史记录来自本次新训练；不是实时推理。新照片检测和重新推理需要骨干权重。
- 生成样本库：` .\.venv\Scripts\python.exe src/build_examples.py --images images `（如在外部目录则替换路径）。输出 `examples/local`，根据人工标签选取真实单果裁剪及manifest，不虚构照片。
- 独立样本推理：` .\.venv\Scripts\python.exe predict.py --sample B01 0 B01_F01 --mode v11 --out runs/sample_test `。如果图片在其他目录，加 `--images "实际目录"`。
- 独立新照片推理：` .\.venv\Scripts\python.exe predict.py --image "D:\test.jpg" --out runs/new_test `。未指定框时整张图片视为单个果实。
- 静态展示网页：`docs/index.html`（非实时推理）。公网仓库/在线推理服务尚未发布，公开原图、标签、特征、模型权重前需课题组授权。

## 复现训练

```powershell
.\.venv\Scripts\python.exe src/train.py --features data/features_B01.pt --device cpu --out runs/B01_retrain
.\.venv\Scripts\python.exe src/calibrate_b01.py --run runs/B01_retrain
```

新实验输出独立保存，不会自动替换本次交付权重。原图重新提取特征时可改用 `--images images` 代替 `--features`，只读B01清单。当前部署的权重位于 `bayberry_app/data/best_heads.pt`，与同目录的校准配置、replay、history和metrics配套。复现训练环境差异可能带来浮点及指标差异。尚未实施人工复核标签或Patch Attention模型。

## 检查

```powershell
.\.venv\Scripts\python.exe bayberry_app/app.py --self-test --device cpu
.\.venv\Scripts\python.exe tests/test_gallery.py
```

实际交付已验证新预测头、数据范围、历史回放、图库HTTP接口、临时测试图裁剪及低分辨率组隔离；真实原图、GPU骨干和摄像头推理需本机验证。
