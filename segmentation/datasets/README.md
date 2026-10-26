# 数据用途与获取

遵循根仓库“原始数据不纳入 Git”的约定，这里仅保存说明和审计元数据。

| 数据 | 用途 | 如何准备 |
|---|---|---|
| CASIA-HWDB2.1 DGRL | 行图、训练文本 LM、作者代理、开发与固定测试 | 单独准备相同的 `HWDB2.1Train/` 与 `HWDB2.1Test/`，或使用组内已添加的 Kaggle Dataset |
| SCUT-onHCCTestDB-SymbolChar | 带标签的数字、标点、字母等轨迹，经渲染训练新增 195 类 | 由组内单独共享原 ZIP，或添加原 SCUT Kaggle Dataset |
| 原 3755 类 CNN | 既有汉字基线 | 根仓库 `models/best.pt`；生成项目输入包时校验原始权重哈希 |

CASIA 作者/行划分和源文件 SHA256 在 `../training/project/manifests/`。
数据角色、去重与评价边界详见 `../METHOD.md`。

SCUT 原 ZIP 4691311 字节，原始 50000 条、195 类；完整轨迹去重后 18992 条。
固定训练/验证为 17055 / 1937 条；最终选中名义 25% 的 4194 条训练轨迹。
作者身份未知，未排除近重复，不声称 SCUT 是作者独立测试。

原包 SHA256：`f67d27b72357b26a4d356e6fa43348b06012370e2af3cd82c97633249eef55d6`。
本目录 `SCUT_audit.json` 保留原核查元数据。

来源记录：

- CASIA：https://nlpr.ia.ac.cn/databases/handwriting/Offline_database.html
- SCUT：https://github.com/HCIILAB/IME_Test/tree/master/SCUT-onHCCTestDB

只调用最终模型不需要这些原始数据；重新训练或执行完整总测试才需要另行准备。
HWDB1.1 GNT 下载包没有参与最终扩展流程，未纳入本目录。
