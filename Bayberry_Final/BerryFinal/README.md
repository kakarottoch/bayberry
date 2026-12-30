# 杨梅贮藏品质分级 · B01 研究展示版

直接打开「展示.html」，无需安装、联网、训练或重新评估。PDF 为四页中文说明。图像未内嵌。选择原工程 images 目录可就地显示原果裁剪。页面仅含实验记录和离线回放，不接收新样本。

## 可选的本地增强功能

将整个 BerryFinal 文件夹放在 Bayberry-LingBot 根目录下，与 .venv 同级，双击 Start.bat，浏览器会自动打开。程序只读取旧工程，保留旧模型与网页。关闭控制台即退出。使用 VS Code 时可打开 BerryFinal 文件夹查看源码。
- Start.bat 和 app.py 使用现有 Python 3.11 环境和 NumPy。点击“解释本帧”重算所选留出记录，并显示三个权重最高的参照果位。每个果位显示该时间窗内加权投票最多的人工等级。
- 新图接入额外依赖原工程的 bayberry_app/model_core.py、Python 包（包括 torch、lingbot_vision、Pillow）与 weights/lingbot-vision-vit-small/model.pt，启动后端时根据文件是否存在显示入口。使用手动框选，不做自动检测。只监听本机，不上传照片。未含新图或摄像头的实机准确率验证。

## 结果与模型

- engine.py 使用 final.npz 的参考特征、人工标签、视觉岭回归系数和决策参数。已用九条轨迹拟合。输入可为 768 维原缓存向量或其前 384 维，时长单位是小时。训练集重代入分数未用作评估。
- folds.npz 为解释历史留出结果而保存各折岭回归参数。参考库按时间排序，每帧依次 B1 至 B9。对任一历史样本，解释时排除该果位全部记录，使用该折独立选择的参数。
- evidence/summary.json 的 nested 是主报告。image 和 time 为纯图像与纯时间对照。fixed 是用九条轨迹选定统一参数再回看各折的探索结果，不能用来代替 nested。without_gate 为移除等外判断优先规则的对照，exclude_same_frame 只在参照投票中排除同拍记录，不是跨时间段验证。accept 和 review 为未预警和预警子集。
- evidence/folds.csv 列出九个果位各自的留出结果。large 表示相差两级或以上的记录数，miss 为人工等外却预测为更好等级的记录数。Macro-F1 主值由全部留出预测合并计算。
- evidence/predictions.csv 有 12,735 行，grade_id 和 pred_id 为 0 至 3，依次对应特级、一级、二级、等外。review 是预警标志，review_status 指先前人工复核状态。ref_ 为辅助缺陷比例，defect_mask 为 0 时该行不计入缺陷评估。frame_index 从 0 开始。
- evidence/matched252.csv 的每行沿用原实验六果训练、一果验证、两果测试的名单。旧模型取原固定阈值实测值。新方案仅在训练六果内做内层逐果选择，原验证位不参与训练或选参。每个训练集合的三个剩余果位轮转，组合相互依赖。old、time、visual、accuracy 分别为旧版、时间、纯图像、融合分级准确率。
- 所有数据均来自 B01。共 1,415 个时刻，9 个固定位置，约 10 分钟一次。原位置和剪裁框保留。模型用于研究演示，尚不能推断外批次准确率。本包含研究特征与标签，请按课题组的数据管理要求保管。
