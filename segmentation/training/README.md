# 训练和测试复现

## 1. 从本仓库生成 Kaggle 输入

在仓库根目录运行：

```bash
python segmentation/training/prepare_inputs.py
```

脚本复用根仓库 `models/best.pt` 的原 3755 类权重，校验其 SHA256，然后输出：

- `training/generated/Segmentation_CNN_project.zip`：基线、数据读取器、作者/行划分。
- `training/generated/04i(test)_input.zip`：最终冻结模型、LM 和历史 04g 对照。

若旧权重放在其他位置，使用 `--baseline-checkpoint 路径`。原始权重若不同则拒绝混用。
`generated/` 和 ZIP 不纳入 Git。

`frozen_input_metadata/` 保存构造原测试输入所需的少量历史文本元数据；其中历史 README 状态是输入冻结时的来源记录，不是当前总测试状态。生成时用原始字节和哈希核对，以兼容已冻结的 notebook。

## 2. 最终测试

Kaggle 添加生成的项目 ZIP、生成的最终输入 ZIP，以及单独准备的 CASIA-HWDB2.1 Dataset。
导入 `../notebooks/04i(test).ipynb`，开启 GPU。
修改首格 PROJECT_ROOT/FROZEN_INPUT 为自己的 Dataset 路径；正常保持 SMOKE_LIMIT=0。

最后一格生成结果 ZIP。模型、作者划分、评分规则和解码参数保持固定，不在测试集调参。
执行版本和已核验结果分别保存在 `notebooks/executed/` 与 `results/final/`。

## 3. SCUT 扩展训练与数据量对照

添加项目 ZIP、CASIA Dataset 和单独共享的 SCUT 原包 Dataset，运行：

`notebooks/Kaggle_04i_SCUT_Training_Fraction_Study.ipynb`

原 CNN 特征及旧输出冻结，只训练新增 195 类；比较三个比例和三个固定种子。
完整训练设置和预先固定选择规则见 notebook 与 `METHOD.md`。

`scut_training.py` 是 POT/标签适配、渲染及冻结特征工具，`ratio_experiment.py` 为等预算比例训练；
`local_scale.py` 为局部尺度估计，`symbol_graph.py` 保留小符号候选消融，`final_evaluation.py` 为固定总评估工具。
这些是研究 helper；直接接入最终系统请使用 `runtime/`。

## 4. 软件环境

推理依赖见 `runtime/requirements.txt`。Notebook 还需要 pandas、Matplotlib、IPython、nbformat 等，Kaggle 环境已提供。
GPU 复测环境记录为 PyTorch 2.11.0+cu128 / NumPy 2.1.3 / Tesla T4。原始训练环境和签名保存在结果 JSON 中；跨环境重训不保证逐位复现。
