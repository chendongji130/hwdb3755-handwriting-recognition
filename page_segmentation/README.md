# Whole-page handwriting recognition — B1

共享的整页到行模块：**页面 → B1 自动切行与排序 → 切字+CNN / CRNN-CTC+LM → 两份整页文本**。
默认入口 `recognize_page.py` 使用 B1 `curved`，不再默认使用旧 B0 单图入口。

## 放在哪个位置

把整个 `page_segmentation/` 放在原仓库根目录，与 `segmentation/`、`crnn_ctc/` 同级：

```text
hwdb3755-handwriting-recognition/
├── segmentation/runtime/     # 已有 CNN 权重与行内切字接口
├── crnn_ctc/                 # 已有 CRNN 权重与推理接口
├── models/                   # 原仓库单字模型，保持原样
└── page_segmentation/        # 本次新增的整个文件夹
```

不要放进 `segmentation/runtime/` 或 `crnn_ctc/`。两条行内路线都由这个共享前端调用。
本包不重复携带模型；默认从相邻的两条路线加载，并按 `configs/recognizer_assets.json` 核对测试版本。

## 环境

本轮验证环境：Python 3.12、PyTorch 2.5.1+cu121、NumPy 1.26.4、SciPy 1.13.1、Pillow 11.1.0、OpenCV 4.10.0.84。
本机已有的 `.venv-gpu` 可直接使用；其他机器建议建立独立环境。

```powershell
# 在仓库根目录执行。GPU 版本先从官方 CUDA 12.1 源安装
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r page_segmentation/requirements.txt
```

仅需要切行、不调用识别模型时，可只安装 `requirements-segmentation.txt`，不需要 PyTorch。
CPU 推理也支持；正式四组结果来自统一 GPU、行图 batch=1。GPU 加速神经网络部分，搜索与解码仍有 CPU 工作。

## 识别一张整页图片

```powershell
python page_segmentation/recognize_page.py --image "page.png" --output page_segmentation/outputs/demo_001 --device cuda
# 没有 GPU 可用 --device cpu；不指定设备会自动选择
```

首次使用新输出目录。主要结果：

- `page_preview.png`：原图上的预测行框及阅读顺序。
- `lines/`：有序行图及掩膜；`page.json` 保存原图坐标和变换。
- `route_a/page.txt`：切字 + CNN 的页面文本。
- `route_b/page.txt`：CRNN-CTC + LM 的页面文本。

```powershell
# 只切行；不读取标注或模型
python page_segmentation/recognize_page.py --image "page.png" --output page_segmentation/outputs/lines_only --segment-only
# 模型不在默认相邻目录时，额外指定含 segmentation/ 和 crnn_ctc/ 的根目录
python page_segmentation/recognize_page.py --image "page.png" --output page_segmentation/outputs/demo_002 --recognizer-root "D:/my_repo"
```

支持当前单栏、横排、深色字浅色背景的范围。真实手机照片的透视、阴影与三人自采集数据尚未验证。

## B1 做了什么

1. 全局倾斜校正；改善不足时保留原图。
2. 对异常高行带做局部检查，补分可能合并的短行。
3. 在相邻候选行间搜索可弯曲边界，用区域掩膜提取灰度行图。

第四项连通域整体归属没有默认启用，其收益不稳定。B0 投影代码保留为 B1 的基础组件与历史对照，不是本入口的默认整页方案。
`page_optimization.py` 与正式实验采用的源码逐字节一致；模型/字符表/LM 不在本模块内重新训练或改写。

## 正式结果

官方历史 `HWDB2.1Test` 全部处理 300 页，主 CER 为同一 **253 页、72053 字**：

| 页面输入 | 切字 + CNN CER | CRNN-CTC + LM CER |
|---|---:|---:|
| GT 行 | 6.85% | 3.57% |
| B1 自动行 | **7.19%** | **2.89%** |

GT/B1 × 两路线共 14070 条唯一行结果，零识别接口失败；没有单独运行 B0 test 对照组。
全部 300 页 B1 行框 F1=98.37%（IoU≥0.5）。这是此前已查看的固定历史 test，不是全新盲测。
CRNN 总体改善主要集中于书写者 1262；其他 248 页 GT/B1 约 2.77%/2.80%。因此不声称 B1 普遍优于 GT。
报告保留了合并行负例、逐书写者统计及 Windows 状态写入故障的恢复记录。

- [官方 test 四组报告](reports/official_test.md)
- [完整 validation 报告](reports/validation.md)：同一 99 页/27928 字，CNN B0→B1=17.37%→8.26%，CRNN=10.91%→3.36%。
- [逐项开发消融](reports/ablation.md)：小样本开发结果，不替代正式范围成绩。
- `results/` 保存汇总 JSON、逐页/书写者 CSV 与少量案例图；没有批量行图或原始数据集。

旧的 7.1883% / 3.3190% 是历史**行级**成绩，不能混作本轮整页 CER。

## 可选：复现四组官方 test

准备原始 `HWDB2.1Test/`，其父目录例如 `D:/CASIA`。固定清单仅含身份与哈希，不含原始图片；标注会从自己的 DGRL 重建。

```powershell
python page_segmentation/reproduce_test.py --data-root "D:/CASIA"
```

该命令显式运行 GT/B1 × 两路线四组 GPU 推理，按每组约 25% 汇报，不会执行 B0 对照。已有非空实验目录会拒绝覆盖。
推理和检测不读参考文本；GT 明确作为单独控制输入，文本只在事后评分使用。

## 审计与发布范围

`PUBLISH_MANIFEST.json` 记录源文件到发布文件的哈希和适配项目；`FILE_SHA256.json` 用于核对本发布包。
`evidence/` 的历史收据、协议和源码快照保留原实验哈希；发布版改变了路径、字体回退、标注重建及报告链接，不能用历史报告哈希直接核对改写后的 Markdown。
原始模型逻辑和 B1 核心保持不变；发布适配后只做有限迁移冒烟验证，不声称重新跑过全部正式实验。

不要上传 `.venv-gpu/`、CASIA 原始数据、整个本机 `outputs/` 或压缩包本身到代码目录。
本模块接入原仓库既有两条识别路线，原作者和模型出处沿用原仓库说明；本包不另行声明原模型或数据的授权。
