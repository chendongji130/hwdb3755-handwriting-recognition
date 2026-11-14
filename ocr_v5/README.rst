整页手写汉字识别 V5
====================

本目录是在原单字 CNN 和团队 CRNN 工作基础上新增的独立整页识别版本。
使用 3907 个有效字符的 CRNN/CTC 图像模型、双层 GRU 语言模型，
融合宽度比例 1.00、0.75、1.25 的识别概率，并联合选择相邻行的候选。
V5 复用 V3/V4 权重，仅优化推理解码。

运行识别
--------

在仓库根目录激活 Python 环境。原实验使用 Python 3.12 / PyTorch 2.11。
RTX 5070 Ti 原环境使用 CUDA 12.8；按自己的平台从 PyTorch 官方安装合适版本。
原 Windows GPU 环境可执行::

    python -m pip install -r ocr_v5/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
    python ocr_v5/predict_page.py path/to/scan.jpg --output path/to/results

不传图片会弹出选择框（需要 tkinter）；Windows 可激活环境后双击
``recognize_page.bat``。``--cpu`` 使用 CPU，``--greedy`` 关闭语言评分。
推理不需要下载数据集，也不依赖原作者的盘符或文件夹。
输出包括 TXT、HTML、分行图及每行图片，默认保存在被 Git 忽略的 ``user_predictions/``。

结果与取舍
----------

字符错误率（越低越好），V4 → V5：

* 自然手写验证集：2.72% → 1.32%。
* 历史3524标注行（V5 使用页面上下文）：2.80% → 1.95%。
* 历史300整页：2.17% → 1.48%。
* 两张个人扫描图：5.11% → 4.47%，错误16 → 14处。
* 随机字串：14.83% → 15.04%，存在退步；原 greedy 为9.94%。

参数只由24名验证写者的1368行选择，随后冻结。历史测试及个人扫描图
在早期版本已被观察过，因此本次属于回归评估，不是全新独立测试。
个人扫描与答案未用于训练或选参。跨行并不总是正确：验证集62行被改动，
其中37行改善、7行退步、18行错误数相同；主要提升来自多视图图像评分。
扫描试跑约8–10秒/页（不含模型加载，后台同时评估，非专门速度基准）。

打开 ``report.html`` 查看汇总，``results/`` 保存汇总指标和选参记录。
``figures/`` 仅含统计图。个人照片、答案、逐图预测、训练文本、图像数据、
候选缓存、优化器断点都未上传。``models/`` 包含运行所需权重和语言统计表，
不是原始数据集；完整模型哈希及来源在 ``provenance.json``。

代码与实验复现
--------------

``engine.py`` 为多视图、候选和跨行动态规划核心；``recognizer.py`` 与
``predict_page.py`` 为图片入口。``test_engine.py`` 可检查跨行概率计算与动态规划。
仓库版本与原本地 V5 保持同样的模型和算法，只调整路径及旧三元模型加载方式；
上传前用两张原图做输出一致性检查，但检查图片与文字结果不随仓库发布。

``data.py``、``generate.py``、``pipeline.py``、``evaluate.py``、
``run_regression.py``、``verify.py``、``build_report.py`` 保留批量实验流程。
复现批量实验需要自行准备原项目的本地实验产物；这不是直接读取原始ZIP的训练入口。
设置 ``HWDB_PROJECT_DIR`` 为包含以下目录的实验根目录：

* ``hwdb21_line_baseline/data``：train/val/test.jsonl 和行图片元数据；
* ``hwdb21_crnn_ctc/cache``：原始行像素缓存与索引；
* ``hwdb21_crnn_expanded``：扩展字表、合成验证/测试缓存、旧评估产物；
* ``hwdb21_context_v4``：旧版汇总及逐图对照产物；
* ``hwdb21_page_ocr_v2``：原自动分行及页面测试产物；
* ``handwriting/evaluation_v2_20261113/inputs``：可选个人扫描配对输入。

个人输入可通过 ``HWDB_PERSONAL_DIR`` 单独指定。先在独立克隆中按顺序执行
``generate.py val``、``pipeline.py``、``run_regression.py``；会生成本机冻结清单，
覆盖该克隆中的配置和实验汇总。完整逐行HTML依赖本地评估图片和TXT，
仓库附带的 ``report.html`` 是不含这些资料的汇总版本。
当前支持直立、单栏手写页面；多栏、表格、姓名、罕见表达和随机字符串仍需校对。
