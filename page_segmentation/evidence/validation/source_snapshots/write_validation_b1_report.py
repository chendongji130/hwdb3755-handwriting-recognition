"""Render the completed frozen B1 validation summary into a reviewable report."""
import json
from prepare_page_manifest import ROOT


def main():
    run=ROOT/'outputs/curved_validation_gpu_v1'
    s=json.loads((run/'analysis/summary.json').read_text(encoding='utf-8'))
    a,b=s['routes']['a'],s['routes']['b']
    pct=lambda n:f'{100*n:.2f}%'
    lines=['# B1 完整 validation 实验报告','',
           '日期：2026-11-10。状态：120 页切行、两条路线识别、固定 99 页评分与完整性核查完成。官方 test 和真实照片未运行。','',
           '## 1. 结果与采用范围','',
           '| 输入 | 切字 + CNN CER | CRNN-CTC + LM CER |','|---|---:|---:|']
    for label,key in [('GT 行参考（旧 CPU）','gt'),('B0 自动行（旧 CPU）','b0'),('B1 curved 自动行（本轮 GPU）','candidate')]:
        lines.append(f'| {label} | {pct(a["metrics"][key]["cer"])} | {pct(b["metrics"][key]["cer"])} |')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,ax=plt.subplots(figsize=(8.2,4.8));x=np.arange(2);width=.24
    for i,(label,key,color) in enumerate([('GT lines (CPU)','gt','#8994a2'),('B0 (CPU)','b0','#d1684b'),('B1 curved (CUDA)','candidate','#249480')]):
        values=[100*r['metrics'][key]['cer'] for r in [a,b]]
        bars=ax.bar(x+(i-1)*width,values,width,label=label,color=color)
        ax.bar_label(bars,labels=[f'{v:.2f}%' for v in values],padding=4,fontsize=10)
    ax.set_xticks(x,['Segmentation + CNN','CRNN-CTC + LM']);ax.set_ylabel('Page CER (%) - lower is better')
    ax.set_ylim(0,21);ax.set_title('Validation: same 99 pages / 27,928 reference characters',pad=16)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax.legend(frameon=False,loc='upper right',fontsize=9)
    fig.text(.08,.015,'Source: analysis/summary.json | Frozen B1; exposed validation, not official test',fontsize=8,color='#555555')
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(run/'analysis/cer_comparison.png',dpi=180);plt.close(fig)
    lines+=['',f'![同页页面 CER 对照](<{(run/"analysis/cer_comparison.png").as_posix()}>)']
    lines+=['','同一 99 页、27928 个原始 Unicode 参考字符；120 页输出全部保留，21 页因预先存在的异常/空转录规则不参与主 CER。无结果驱动筛页，无额外文本归一化。主 CER 为总编辑数除以总参考字符数，不是逐页百分比平均。','',
            'B1 保留整体倾斜校正、异常高行带补分、动态规划曲线边界与几何区域掩膜。第四项连通域归属不启用。原始 B0、模型和权重保持不变；此前默认单图入口也未在本轮自动替换。','',
            '| 路线 | B0 编辑数 | B1 编辑数 | CER 减少（百分点） | 改善 / 持平 / 退步页 |','|---|---:|---:|---:|---:|']
    for name,r in [('CNN',a),('CRNN',b)]:
        reduction=100*(r['metrics']['b0']['cer']-r['metrics']['candidate']['cer'])
        lines.append(f'| {name} | {r["metrics"]["b0"]["edits"]} | {r["metrics"]["candidate"]["edits"]} | {reduction:.2f} | {r["improved_pages"]} / {r["tied_pages"]} / {r["worse_pages"]} |')
    lines+=['','| 路线/输入 | 替换 S | 删除 D | 插入 I | 零编辑页面 /99 |','|---|---:|---:|---:|---:|']
    for name,r in [('CNN',a),('CRNN',b)]:
        for label,key in [('GT','gt'),('B0','b0'),('B1','candidate')]:
            e=r['error_types'][key]
            lines.append(f'| {name} {label} | {e["substitutions"]} | {e["deletions"]} | {e["insertions"]} | {r["zero_error_pages"][key]} |')
    lines+=['','## 2. 剩余瓶颈如何解释','']
    for name,r in [('CNN',a),('CRNN',b)]:
        gap=100*(r['metrics']['candidate']['cer']-r['metrics']['gt']['cer'])
        lines.append(f'- {name}：B1 相对 GT 行参考的净 CER 差为 {gap:+.2f} 个百分点。')
    lines+=['','输入对照可以判断页面到行流程的净影响，不能把某个差值直接当作“切割造成的错误数”，也不能把 GT 编辑数/B1 编辑数换算为识别瓶颈占比；不同输入上的错误可能互相抵消，留白和缩放也会影响识别。GT 行不是数学性能上限。','',
            '结论适用于已暴露的同域 validation。检查点/解码此前用过 validation，同域语言模型和文本重合情况沿用此前报告；这不是全新盲测、手机照片泛化或纯网络架构比较。','',
            '## 3. 切行质量与顺序','',
            f'- 全部 120 页：GT {s["geometry"]["gt_lines"]} 行，预测 {s["geometry"]["pred_lines"]} 行，TP={s["geometry"]["tp"]}、FP={s["geometry"]["fp"]}、FN={s["geometry"]["fn"]}；IoU≥0.5 一对一框匹配 F1={pct(s["geometry"]["f1"])}，旧 B0 为 94.54%。',
            f'- 同一 99 页主 CER 集：B1 行框 F1={pct(s["primary_geometry"]["f1"])}，旧 B0 为 95.11%。',
            f'- 行数相同页面 {s["same_line_count_pages"]}/120，全部框匹配页面 {s["all_boxes_matched_pages"]}/120；两者不能混为一谈。',
            f'- 已匹配行对的顺序逆序数：{s["order_inversions"]}。这只评价已匹配行，不代表漏检/合并行的阅读顺序都正确。',
            f'- GT 前景点区域覆盖率={pct(s["geometry"]["foreground_region_recall"])}。这是事后坐标/区域覆盖，不是旋转后灰度保真度。框 IoU 使用原图轴对齐包围框，不是多边形 IoU。','',
            '达到角度搜索边界的页面：'+', '.join(p.split('--')[1] for p in s['boundary_angle_pages'])+'。按冻结 ±7° 范围运行，本轮不据此改参重跑。','',
            '## 4. 退步与改善案例','']
    for name,r in [('CNN',a),('CRNN',b)]:
        if name=='CNN':
            marker=lines.index('## 4. 退步与改善案例')
            grouped=['主 CER 的 99 页再按框匹配情况分组（仍全部纳入主成绩，不排除困难页）：','',
                     '| 路线/组别 | 页数 | GT CER | B1 CER |','|---|---:|---:|---:|']
            for group_route,group_result in [('CNN',a),('CRNN',b)]:
                for label,key in [('全部框匹配','all_boxes_matched'),('存在框未匹配','box_mismatch')]:
                    g=group_result['geometry_groups'][key]
                    grouped.append(f'| {group_route} {label} | {g["pages"]} | {pct(g["cer"]["gt"])} | {pct(g["cer"]["candidate"])} |')
            grouped+=['','全部框匹配的 80 页上，两路线 B1 已接近各自 GT 行输入；存在框未匹配的 19 页仍有较明显的输入差距。这支持将多数正常页面的优化重点转向行内识别链路，同时继续关注少数切行失败页。该事后分组不是因果错误占比分解，框匹配通过也不保证笔画毫无损失。','']
            lines[marker:marker]=grouped
        lines += [f'### {name}','', '| 页面 | GT 编辑数 | B0 | B1 | B1−B0 |','|---|---:|---:|---:|---:|']
        for p in r['top_regressions']:
            lines.append(f'| {p["page_id"].split("--")[1]} | {p["gt"]["edits"]} | {p["b0"]["edits"]} | {p["candidate"]["edits"]} | {p["delta_edits_vs_b0"]:+d} |')
        lines+=['','较大改善案例：'+ '；'.join(f'{p["page_id"].split("--")[1]}：{p["b0"]["edits"]} → {p["candidate"]["edits"]} 次编辑' for p in r['top_improvements'][:3])+'。','']
        lines+=['相对 GT 行仍有较大净差的页面：'+ '；'.join(f'{p["page_id"].split("--")[1]}：GT {p["gt"]["edits"]} / B1 {p["candidate"]["edits"]} 次编辑' for p in r['largest_gaps_vs_gt'][:3])+'。这些页面即使相对 B0 有改善，也应作为剩余页面输入问题检查。','']
    lines += [f'已导出各路线前两张退步页、最大改善页及相对 GT 残差较大页的 B0/B1 并排框图、实际 B1 行裁图，以及 GT、两路线完整转录。见 [案例与逐页数据](<{(run/"analysis").as_posix()}/>)。报告结论保留这些负例，不把整体改善描述为所有页面都改善。','',
              '实际裁图已检查到一个明确残留失败：1216-P19 的第一张 B1 行图仍含两行文字，局部补分诊断为 `no_second_supported_peak`，最终只输出 11 行而 GT 为 12 行。该页 CRNN 的 GT/B0/B1 编辑数为 18/163/65，CNN 为 28/195/72。应将它视为页面切行仍需改进的案例；总体 CER 接近 GT 不能抹掉这类失败。','',
              '## 5. GPU、缓存与执行审计','',
              '- GPU 环境为 PyTorch 2.5.1+cu121，RTX 4060 Laptop GPU；batch=1、每 worker 4 个 CPU 线程，CRNN beam+训练文本 LM，CNN 原冻结解码。两路线使用同一批 B1 自动行。',
              '- 本轮新识别 B1 1355 行/路线，共 2710 条唯一结果。CRNN 无结果缓存；CNN 先串行完成部分行，再按不重叠整页分成四个 worker，复用这次 GPU 串行阶段的 117 条成功检查点，其余新算。目录中保留中断记录和各 shard provenance，不把检查点复用算作新增独立样本。',
              '- GT/B0 主对照复用此前 CPU 结果。设备桥接抽查用六页各前两张 GT 行和前两张 B0 行，每路线 24 个相同输入、两路线共 48 个输出，全部与旧 CPU 文本一致。两模型、字符表、语言模型和解码设置哈希一致；GPU/CPU 构建与设备不同。',
              '- 设备抽查不是全输入数值等价证明。表格属于旧 CPU 基线与本轮 GPU B1 的实际比较，支持改进有效，但不应宣称是已穷尽控制所有设备差异的纯分割消融。若后续需要严格的同设备对照，应另补 GPU GT/B0，不在本轮无依据扩大全量任务。',
              '- 配置、代码和数据清单在主实验前冻结；中途仅调整 CNN 任务分发，不修改检测器、裁图、模型或解码。主评分器核验恰好 120/99 页与 27928 字；合并器核验所有 line/page ID 恰好出现一次。',
              f'- 输入页面 120 张哈希复核通过；{s["integrity"]["unchanged_vendor_files_excluding_pyc"]} 个非缓存 vendor 文件哈希不变；6 项切行测试通过。全部 2710 条 B1 行调用零接口失败。','',
              f'- CRNN 本轮 worker 用时约 {b["execution"].get("elapsed_seconds",0)/60:.2f} 分钟；CNN 四份任务阶段墙钟约 {a["execution"].get("shard_wall_seconds",0)/60:.2f} 分钟，之前串行阶段另计。耗时含 CPU 搜索/解码与 IO，不能当作纯 GPU kernel benchmark。','',
              '## 6. 复现与后续','',
              '冻结配置：`configs/curved_validation_gpu_v1.json`；开始前协议：`reports/curved_validation_gpu_v1_protocol.json`；主目录：`outputs/curved_validation_gpu_v1`；设备桥接：`outputs/curved_validation_gpu_bridge_v1`。原始 `optimization_v1.json` 的算法参数一致，新增配置只更改实验范围与设备元数据。','',
              '复现时在 GP 根目录使用新的输出目录：','',
              '```powershell',
              r'& .\.venv-gpu\Scripts\python.exe 整页切割/run_page_optimization.py --manifest 整页切割/data/manifests/val_images.jsonl --config 整页切割/configs/curved_validation_gpu_v1.json --variant curved --output 整页切割/outputs/curved_validation_new',
              r'& .\.venv-gpu\Scripts\python.exe 整页切割/evaluate_optimization.py --run 整页切割/outputs/curved_validation_new --gt-manifest 整页切割/data/manifests/val_pages_ready.jsonl',
              r'& .\.venv-gpu\Scripts\python.exe 整页切割/recognize_optimization.py --run 整页切割/outputs/curved_validation_new --device cuda --no-cache --routes a b',
              r'& .\.venv-gpu\Scripts\python.exe 整页切割/score_optimization.py --run 整页切割/outputs/curved_validation_new --route a --baseline 整页切割/outputs/validation_v1',
              r'& .\.venv-gpu\Scripts\python.exe 整页切割/score_optimization.py --run 整页切割/outputs/curved_validation_new --route b --baseline 整页切割/outputs/validation_v1',
              '```','',
              '以上通用命令的 CNN 为单 worker；本轮四份任务与串行检查点的合并实现在 `recognize_validation_shards.py`，其 RUN 固定为本轮目录，属于本轮可审计执行记录，不应在已完成目录直接重复启动。','',
              '后续先审阅结果与少量退步页；需要修改时只跑固定开发页和受影响页面。配置最终确定后再安排官方历史 test 比较与三人六页真实照片评估，不在本轮自动追加。']
    path=ROOT/'reports/B1完整validation报告_20261110.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(path)


if __name__=='__main__':main()
