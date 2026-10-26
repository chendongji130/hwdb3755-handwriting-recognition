# Segmentation + CNN

本目录保存中文手写文本行识别的**多候选切割、统一扩展 CNN 与字符上下文联合搜索**，包括最终模型、方法代码、训练/测试 notebook 和主要实验结果。

最终采用 **04i 25% / seed 2026 + B 原候选图**；04j 未带来净收益，新增评分不启用。04i(test) 是该冻结方案的总评估。

## 最终结果

同一正式测试清单：3524 行产生预测，3432 条有效行、83761 个参考字符进入主评分，覆盖 60 位 CASIA 测试作者。

| 指标 | 旧 04g | 04i(test) |
|---|---:|---:|
| CER | 16.2582% | **7.1883%** |
| 整行完全正确率 | 1.1072% | **33.1294%** |
| 总编辑数 | 13618 | **6021** |

评分保留标点、数字和表外字符。这是此前已查看过的同一正式测试集上的**冻结复测**，不是全新盲测；输入使用真实行区域，不代表自动整页行检测效果。数字/标点仍是短板，253 个可评分页面中没有整页完全正确，全文输出仍需校对。

## 先看这些

- [方法与数据说明](METHOD.md)：方法流程、数据作用、训练、选择与限制。
- [最终模型与运行](runtime/README.md)、[Python 接口](runtime/接口说明.md)。
- [最终核验报告](results/final/核验报告.md)、[逐行预测](results/final/line_predictions.jsonl)。
- [数据来源和获取](datasets/README.md)、[训练与测试复现](training/README.md)。

## 运行最终模型

```bash
cd segmentation/runtime
python demo.py line.png
python pipeline.py line.png --device cpu
```

依赖见 `runtime/requirements.txt`；GPU 可使用 `--device cuda`。只推理不需要原始数据。
输入是已裁出的单行图；输出完整行文字、按阅读顺序的字符框及候选分数。

## 目录

```text
segmentation/
├── runtime/       # 最终 3950 类模型、原推理代码、薄接口
├── notebooks/     # 可运行 notebook；executed/ 内为实际执行版本
├── training/      # 数据适配、训练/评估 helper、固定清单及输入包生成工具
├── results/       # final/ 最终结果；ablations/ 主要消融和选择记录
├── datasets/      # 数据说明和审计元数据，不含原始数据
├── METHOD.md
└── FILE_SHA256.json
```

原始 CASIA/SCUT 数据、特征缓存、重复历史模型和完整本地交接档案不纳入 Git。
需要完整历史时由组内单独共享“切割交接”目录。

## 模型与分工

根仓库原 3755 类汉字 CNN 是组员已有基线；本目录实现/验证在其基础上的切割、统一字符扩展及联合解码路线。
最终权重为 `runtime/best.pt`，3950 类；不要和根仓库的旧字表混用，也不要重排类别索引。
与 CRNN-CTC 对比时使用相同 manifest、原始转写、排除规则和 CER 定义。

模型 SHA256：`080ca40a97487feade10fce62ccd73770ab5a9223a097250f0a5e7594e7b9c03`。
