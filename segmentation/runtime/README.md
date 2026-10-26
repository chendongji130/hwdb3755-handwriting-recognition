# 最终冻结模型与推理

模型为 04i p025_seed2026、3950 类，采用 B 旧候选图和字符 n-gram 联合搜索。
固定正式复测 CER 7.1883%，整行完全正确率 33.1294%；同一已查看测试集上的冻结复测，不是新盲测。

在本目录运行：

```bash
python demo.py line.png
python pipeline.py line.png --device cpu
```

GPU 环境可使用 cuda。输入必须是已定位的单行图，本模块不做自动页面行检测。
依赖见 requirements.txt；接入见 [接口说明.md](接口说明.md)。

FINAL_EVALUATION.json 是正式复测摘要，更多证据在 ../results/。
inference_config.json 保留 04j 冻结时的来源状态字段，当前完成状态以 FINAL_EVALUATION.json 为准。
sha256.json 覆盖原推理文件；根目录 FILE_SHA256.json 覆盖本上传目录全部文件。
