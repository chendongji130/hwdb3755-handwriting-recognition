CASIA-HWDB1.1：3755 类手写汉字识别
================================

单人字迹验证：V1
----------------

``writer_verification_v1/`` 新增“本人 / 其他人”五字验证模型，支持我、成、学、家、道。
代码、训练权重、数值结果和离线报告已包含；原始数据及个人扫描未上传。
原测试平衡准确率 97%；新增本人纸页正确接受率 80%（16/20）。
原测试的正样本来自同一张纸，新页尚无其他写者样本，详见
`字迹验证说明 <writer_verification_v1/README.rst>`_。运行::

    python writer_verification_v1/predict.py path/to/single_character.png --character 我

整页识别最新版本：V5
-------------------

``ocr_v5/`` 新增可独立运行的整页识别版本，包含扩展字表 CRNN、GRU 语言模型、
多视图候选融合和跨行评分。历史300页字符错误率为1.48%，两张个人扫描为4.47%；
这些是历史回归样本。随机字串有退步，详见 `V5 说明 <ocr_v5/README.rst>`_。
推理权重已包含，数据集、个人扫描与答案未上传。运行::

    python ocr_v5/predict_page.py path/to/scan.jpg

下面保留原单字 CNN 的说明；团队的其他实现仍位于各自目录。

使用 CNN 识别 GB2312 全部 3755 个一级汉字，输入为浅色背景上的单个深色汉字。
基于 500 类模型初始化后，全部参数继续训练 25 轮。

实验结果
--------

* 测试 Top-1：96.2289%；Top-5：99.3343%；Macro F1：0.962333。
* 训练 / 验证 / 测试样本：807960 / 89798 / 223991。
* 书写者：216 / 24 / 60 人，三组互不重叠，与 500 类预训练使用同一划分。
* 模型参数：4,341,323；最佳轮次：25；验证 Top-1：95.7093%。
* RTX 5070 Ti 上训练及逐轮验证共约 20.83 分钟，不含预处理与最终测试。

打开 ``HWDB3755_results.html`` 查看完整报告，或查看已执行的
``HWDB3755_results.ipynb``。``results/`` 保留指标、每类指标及训练曲线数据；
``figures/`` 保留曲线和少量样例可视化。

仓库范围
--------

包含代码、类别映射、划分审计、报告，以及 ``models/best.pt``（3755 类最佳模型）
和 ``models/initial_500.pt``（500 类初始化模型），两个权重合计约 28 MB。
不包含原始或预处理数据集、独立样例图片、优化器续训断点、逐图预测和完整混淆矩阵。
报告中的少量样例图仅用于说明识别效果。完整原始实验文件仍保留在本地。

环境与单字预测
--------------

已验证环境：Python 3.12.3、PyTorch 2.11.0+cu128、CUDA 12.8。
建议使用独立虚拟环境，在仓库根目录执行::

    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
    python predict.py "你的单字图片.png"
    python predict.py "你的单字图片.png" --cpu

预测返回前五个候选字。推理不需要下载数据集。
预处理保持比例缩至不超过 56×56、居中补白至 64×64、反色并除以 255。
当前模型不支持整页识别或未知字拒识；softmax 得分不是校准后的正确概率。
官方扫描数据的准确率不能直接代表手机照片效果。

复现训练
--------

请从 CASIA 官方下载页面自行获取离线手写单字图片 GNT 数据，并遵守数据方使用条件：
https://nlpr.ia.ac.cn/databases/handwriting/Download.html

需要以下三个文件（不要下载特征数据替代它们）：

* Gnt1.1TrainPart1.zip
* Gnt1.1TrainPart2.zip
* Gnt1.1Test.zip

将三个文件放在本地同一目录，再执行::

    python run_experiment.py --data-dir "E:/neural/proj/hwdb_gnt"

也可逐步执行::

    python prepare_data.py --data-dir "E:/neural/proj/hwdb_gnt"
    python train.py
    python build_outputs.py

路径可换成自己的目录，也可设置环境变量 ``HWDB_DATA_DIR``，默认目录为 ``raw_data/``。
预处理在 ``data/`` 生成约 4.6 GB 数据，不会被 Git 跟踪。
训练脚本将训练/验证像素放入 GPU，已在 16 GB 显存设备上验证；当前训练依赖支持 BF16 的 CUDA GPU。
生成中文图表需要系统安装中文字体（Windows 默认微软雅黑；其他系统可设置 ``HWDB_FONT`` 为字体文件路径）。

重新训练会更新当前目录的权重、指标和报告，建议另行克隆一份进行实验。
若本地已有 ``models/last.pt``，训练脚本将检查配置后自动续训。
固定随机种子为 2026，GPU 运算不保证跨环境逐位一致。
原实验环境版本记录在 ``requirements.txt``，原训练配置保留在 ``results/config.json``。

评估说明
--------

根据验证集准确率选择模型，完成训练后才评估官方测试集。
此前 500 类实验已经评估过同一官方测试集的 500 类子集；该得分未用于本次参数或模型选择。
新增 3255 类子集 Top-1 为 96.1536%，来自同一次 3755 类预测，未缩小候选类别。
发布版仅调整本地路径配置和运行入口；模型及记录的训练结果与原实验一致。

最佳模型 SHA-256::

    e399911f35dc9f403f8daac44e9e796ce56bdda54db81e77c555b8eb7929b247
