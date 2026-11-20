单人字迹验证 V1
==============

在已知单字为“我、成、学、家、道”之一的前提下，判断字迹来自目标写者 A 还是其他写者。
这是字迹二分类实验，整页文字转录请使用仓库的 ``ocr_v5/``。

模型与结果
----------

冻结原 3755 类 CharacterCNN，提取 512 维特征；分类头为 StandardScaler +
LogisticRegression（C=1，class_weight=balanced）。阈值固定为 0.5。
两个模型文件已包含，约 17.5 MB；它们与本地训练版本 SHA-256 完全一致。

* 原测试：平衡准确率 97.00%，普通准确率 98.75%；本人接受 19/20，其他人拒绝 297/300。
* 新纸页 ``another.jpg``：用户在首次预测完成后确认由本人书写；本人接受 16/20（80%），误拒 4/20（20%）。
* 新页逐字接受：我 4/4、成 3/4、学 3/4、家 4/4、道 2/4。
* 新页只有本人样本，无法计算其他人误接受率，也不应把 80% 称作双类别平衡准确率。

原正样本的训练/验证/测试全部来自同一张纸（60/20/20 字，按物理行分组）；
CASIA 负样本按 216/24/60 位写者隔离。写者标签与采集来源存在关联。
新页结果提示仍需改善跨纸页稳定性，并补同设备采集的其他写者验证。
模型分数未经独立校准，不是可信身份概率；整页结论仅为逐字多数投票。

直接使用
--------

在仓库根目录执行（无需下载训练数据）::

    python -m pip install -r writer_verification_v1/requirements.txt
    python writer_verification_v1/predict.py path/to/single_character.png --character 我
    python writer_verification_v1/predict.py path/to/single_character.png --character 我 --cpu

输入必须是独立单字、深色字浅色背景。``--character`` 是已知字的声明和支持范围检查；
分类器使用图像 CNN 特征，并没有把该参数输入额外的文字类别分支。
首次安装 PyTorch 时请根据机器选择对应的 CUDA 或 CPU 发行版本。
原环境：Python 3.12.3、PyTorch 2.11.0+cu128、scikit-learn 1.8.0。

文件说明
--------

* ``models/character_encoder.pt`` / ``models/writer_head.joblib``：冻结 CNN / 二分类头；``sha256.json`` 记录完整性。
* ``results/``：训练配置选择、原测试逐字数值、指标及验证记录。
* ``external_tests/another_20261120/``：新页逐字数值、用户确认、汇总及出版转换记录。
* ``Writer_Verification_V1_results.html``：离线报告；可运行 ``python writer_verification_v1/build_report.py`` 重建。
* 原始 GNT、个人扫描、切分字图、像素缓存、特征缓存均未上传。报告只包含统计图与数值。

复现训练
--------

``prepare_data.py`` 保留原目标纸页的人工布局标注，必须使用原纸页；它不是任意纸页自动切字工具。
原纸页未随仓库发布，其他成员拿到私下共享的数据后才能精确复现训练。
新纸页应另做布局核对和独立测试；不要用本次外部测试选阈值后再把它当作全新测试。

准备 CASIA GNT 三个归档、原目标纸页以及根目录 CNN 资源后运行::

    python writer_verification_v1/prepare_data.py --source-sheet path/to/original_target_sheet.jpg --gnt-dir path/to/gnt --base-project .

核对生成的 ``figures/target_crops_review.png``，确认后在 ``results/segmentation_audit.json``
中把 ``review_status`` 设为 ``passed_visual_review``，然后运行::

    python writer_verification_v1/train.py
    python writer_verification_v1/verify.py
    python writer_verification_v1/build_report.py

``verify.py`` 需要本地完整数据。重训会改写本目录的模型和结果，请使用单独副本；
本次上传没有重新训练，也没有修改 V5 OCR。
字体可通过 ``HWDB_FONT`` 指定；数据路径也支持 ``HWDB_TARGET_SHEET``、``HWDB_GNT_DIR``、``HWDB_BASE_DIR``。
