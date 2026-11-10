from release_data import font
"""Create the final four-group historical official-test report from saved scores."""
import json
import csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from prepare_page_manifest import ROOT,read_jsonl
from prepare_pages import json_file

RUN=ROOT/'outputs/b1_official_test_gpu_v1'


def main():
    s=json.loads((RUN/'analysis/summary.json').read_text(encoding='utf-8'))
    status=json.loads((RUN/'status.json').read_text(encoding='utf-8'))
    p=json.loads((RUN/'protocol.json').read_text(encoding='utf-8'))
    pct=lambda x:f'{100*x:.2f}%'
    m=lambda kind,route:s['groups'][f'{kind}_{route}']['metrics']
    lines=['# B1 官方历史 test：GT/B1 × CNN/CRNN 四组实验报告','',
           '实验始于 2026-11-10。仅运行用户指定的四组：B1→CNN、B1→CRNN、GT 行→CNN、GT 行→CRNN；没有单独运行 B0 对照实验，也没有根据 test 调整参数。','',
           '## 1. 主结果','',
           '**同一 253 页、72053 个原始 Unicode 参考字符，全部使用 GPU、batch=1。**','',
           '| 页面输入 | 切字 + CNN CER ↓ | CRNN-CTC + LM CER ↓ |','|---|---:|---:|',
           f'| GT 原始隔离行图 + GT 顺序 | {pct(m("gt","a")["cer"])} | {pct(m("gt","b")["cer"])} |',
           f'| B1 自动行图 + 预测顺序 | {pct(m("b1","a")["cer"])} | {pct(m("b1","b")["cer"])} |',
           f'| B1 相对 GT 的净差（百分点） | {s["routes"]["a"]["b1_minus_gt_cer_pp"]:+.2f} | {s["routes"]["b"]["b1_minus_gt_cer_pp"]:+.2f} |','',
           '这次 GT 与 B1 均重新推理，没有复用旧 CPU 预测。模型、字符表、解码器及训练文本语言模型保持一致。输入变化包括行定位、切行、顺序、留白、旋转和邻行前景；GT 为原始隔离行，而整页还原在交叠处按较深灰度合并，不能保证无损逆向恢复每行。因此净差不应被解释为某一种切割错误的精确占比。GT 行也是一种输入参照，不是数学性能上限。','',
           '## 2. 数据范围','',
           '- 来源：本地 `HWDB2.1Test` 的 300 个 DGRL 文件、60 位书写者，沿用原固定 test 清单；不与 train/validation 的书写者混合。',
           '- 全部 300 页和 3524 张 GT 行图都生成输出；B1 的自动行数见下表。',
           '- 主页面 CER：253 张转录完整有效的页面、72053 字。其余 47 页按之前已有的异常/空标签规则不计主 CER，但保留预测并参与全部页面的几何评估。未按识别难度、词表覆盖或结果筛页。',
           '- 另单列全部 3432 条有效 GT 行、83761 字的行级成绩，以对应历史行测试的范围；它与主页面成绩的页面/字符集合不同。',
           '- 这批 test 此前已被队友的行内识别实验查看过，因此应称为固定历史测试集比较，而不是全新盲测。三人真实手写照片未纳入本轮。','',
           '| 实验组 | 处理页数 | 行任务 | 接口失败行 |','|---|---:|---:|---:|']
    names={'b1_a':'B1 → CNN','b1_b':'B1 → CRNN','gt_a':'GT → CNN','gt_b':'GT → CRNN'}
    for name in ['b1_a','b1_b','gt_a','gt_b']:
        g=s['groups'][name];lines.append(f'| {names[name]} | 300 | {g["jobs"]} | {g["failed_lines"]} |')
    reused=sum(g['reused_results'] for g in status['groups'].values())
    if (RUN/'execution_revision_01.json').exists():
        lines+=['',f'运行中曾遇到 Windows 进度文件原子替换的读写锁冲突。已对写入增加有界重试，并通过两项针对性复现测试；从本次 GPU 检查点恢复 {reused} 条结果。原始协议、原始源码快照及 `execution_revision_01.json` 全部保留，当前有效执行来源另存 `effective_protocol.json`。未改检测器、模型、参数、解码或评分公式；最终每个行任务恰好一份结果，不把恢复复用计为额外样本。']
    lines+=['',
            'CER 使用每页原始 Unicode 字符的 Levenshtein 编辑数，总编辑数除以总参考字符数；不平均逐页 CER，不改变空格、标点、全半角或数字。页面评分不额外插入换行；展示 TXT 保留分行。漏行、额外行及顺序错误不会因行框匹配失败而被排除。','',
            '## 3. 编辑类型与逐页差异','',
            '| 实验组 | 替换 S | 删除 D | 插入 I | 总编辑数 | 零编辑页 /253 |','|---|---:|---:|---:|---:|---:|']
    for name in ['gt_a','b1_a','gt_b','b1_b']:
        e=s['groups'][name]['metrics']
        lines.append(f'| {names[name]} | {e["substitutions"]} | {e["deletions"]} | {e["insertions"]} | {e["edits"]} | {e["exact_pages"]} |')
    for route,label in [('a','CNN'),('b','CRNN')]:
        r=s['routes'][route]
        lines+=['',f'{label} 相对 GT 行输入：B1 编辑数减少 {r["b1_better_pages"]} 页、相同 {r["equal_edit_pages"]} 页、增加 {r["b1_worse_pages"]} 页。编辑数相同不代表输出文本完全相同。']
    lines+=['','## 4. B1 切行质量','',
            f'- 全部 300 页：GT {s["geometry"]["gt_lines"]} 行、B1 {s["geometry"]["pred_lines"]} 行，TP={s["geometry"]["tp"]}、FP={s["geometry"]["fp"]}、FN={s["geometry"]["fn"]}，行框 F1={pct(s["geometry"]["f1"])}。',
            f'- 主 CER 的 253 页：行框 F1={pct(s["primary_geometry"]["f1"])}。',
            f'- 行数相同 {s["same_line_count_pages"]}/300 页，全部框匹配 {s["all_boxes_matched_pages"]}/300 页。数量正确不是成功条件。',
            f'- 已匹配行对的顺序逆序数：{s["matched_order_inversions"]}。未匹配行仍计入页面识别错误，不能据此声称所有页面顺序都完美。',
            f'- GT 前景点区域覆盖率：{pct(s["geometry"]["foreground_region_recall"])}。这是事后原图坐标映射/区域覆盖；不是旋转插值后的灰度保真度。框匹配采用原图包围框 IoU≥0.5，不是多边形 IoU。','',
            '| 事后诊断分组 | 页数 | GT CER | B1 CER |','|---|---:|---:|---:|']
    for route,label in [('a','CNN'),('b','CRNN')]:
        for key,title in [('all_boxes_matched','全部框匹配'),('box_mismatch','存在框未匹配')]:
            g=s['routes'][route]['geometry_groups'][key]
            lines.append(f'| {label} / {title} | {g["pages"]} | {pct(g["gt_cer"])} | {pct(g["b1_cer"])} |')
    lines+=['','该分组只用于解释误差，所有 253 页仍保留在主 CER 中；框匹配通过不等于裁图笔画无损。','',
            '达到 ±7° 搜索边界的页面：'+(', '.join(p.split('--')[1] for p in s['boundary_angle_pages']) or '无')+'。本轮保持冻结范围，不根据这些页面改参。','',
            '## 5. 代表性失败和输入敏感性','']
    for route,label in [('a','CNN'),('b','CRNN')]:
        lines += [f'### {label}','', '| 页面 | GT 编辑数 | B1 编辑数 | 净增量 |','|---|---:|---:|---:|']
        for r in s['routes'][route]['largest_input_gaps']:
            lines.append(f'| {r["page_id"].split("--")[1]} | {r["gt_edits"]} | {r["b1_edits"]} | {r["delta_edits"]:+d} |')
    lines+=['',f'对应的自动行框、实际 B1 行图和完整 GT/两路线转录见 [案例与逐页数据](<{(RUN/"analysis").as_posix()}/>)。',
            '实际裁图确认的残留失败：1266-P20 的第 10 张 B1 行图仍合并了两行文字，GT 为 12 行而 B1 输出 11 行；高行带补分诊断为 `no_second_supported_peak`。该页 CNN 的 GT/B1 编辑数为 8/49，CRNN 为 5/47。这个例子说明整体成绩较好仍不能等同于切行完全正确，本轮保留失败而不针对 test 调参。','',
            '某些自动裁图可能优于原始 GT 行输入，因为留白、缩放和邻域不同；不能因此认为有数据泄漏，也不能把这些改善抵消后的净差解释成逐笔画因果归因。','',
            '## 6. 与历史行内测试的关系','',
            '| GT 行级测试：3432 行 /83761 字 | 本轮 GPU batch=1 CER | 历史记录 CER |','|---|---:|---:|']
    for route,label,old in [('a','切字 + CNN','7.1883%'),('b','CRNN + LM','3.3190%')]:
        metric=s['groups'][f'gt_{route}']['all_valid_gt_line_metrics']
        lines.append(f'| {label} | {pct(metric["cer"])} | {old} |')
    lines+=['','此表用于区分行级和页面级范围，不把推理设备、PyTorch 构建或 batch/padding 差异引起的变化当作新模型增益。尤其 CRNN 的当前 BiLSTM 已有 batch 右侧 padding 敏感记录；主表始终采用本轮统一 batch=1 的同设备 GT/B1 对照。未做本轮 LM 开关消融，不能单独归因语言模型收益。同域训练文本存在重复内容，不能把结果外推为新内容或手机照片泛化。','',
            '## 7. 冻结、审计与执行','',
            '- B1 为此前 validation 验证的 `curved`：整体倾斜校正、异常高行带补分、曲线边界及几何区域掩膜；第四项连通域归属不启用。检测器源码与验证版哈希一致。',
            '- 原图以白底逐像素最小值还原，所有 PNG 逐像素读回核验；GT 行直接从原 DGRL 隔离行图导出。检测输入仅含图片路径、尺寸、ID 和哈希，识别输入不含参考文字。GT 只作为显式控制输入和事后评分。',
            '- 每组 300 个全局唯一 page_id。CNN 各分三份不重叠整页任务，CRNN 各一份，共八个独立 worker；同样的两份 GT/B1 行图分别输入两条路线。',
            '- GPU 环境为 PyTorch 2.5.1+cu121 / CUDA runtime 12.1，RTX 4060 Laptop GPU。batch=1，每 worker 4 个 CPU 线程；权重、字符表、解码和训练文本 LM 固定。',
            '- 每组只在约 25%、50%、75%、100% 输出行数进度；逐行结果在后台独立保存。没有跑 B0，也没有覆盖之前 validation 的预测。',
            f'- 复核 300 张原图及源 DGRL、所有识别行图哈希；{s["integrity"]["unchanged_vendor_files_excluding_pyc"]} 个非缓存 vendor 文件保持不变；模型/参数与冻结协议一致。结果身份为（实验组，job_id）；合并核对每个组内任务及页面恰好一次。',
            f'- 四组识别阶段墙钟约 {status["elapsed_seconds"]/60:.2f} 分钟，页面还原/切行/评分另计；该时间包含 CPU 搜索、解码、文件 IO 和共享 GPU 调度，不是纯 GPU kernel benchmark。','',
            '## 8. 文件与复现','',
            f'- 主实验目录：[b1_official_test_gpu_v1](<{RUN.as_posix()}/>)。',
            '- `frozen_config.json`、`protocol.json`、`effective_protocol.json`、`execution_revision_01.json`、`source_snapshots/`：冻结参数、输入哈希、模型来源、进度写入修复记录与前后源码快照。',
            '- `groups/{b1_a,b1_b,gt_a,gt_b}/pages/`：每组全部 300 页 TXT；`line_predictions.jsonl` 和 `page_predictions.jsonl` 保存机器可读结果。',
            '- `analysis/per_page.csv`、`per_writer.csv`、`valid_gt_lines.csv`、`summary.json`：同页、书写者及历史行级范围的评分数据。',
            '- `prepare_official_test.py`、`segment_official_test.py`、`official_test_recognition.py`、`evaluate_official_test.py`：准备、切行、四组识别及事后评分。脚本 RUN 指向本轮固定目录，已完成目录不会默默重新推理或覆盖；重复完整实验应使用新目录。','',
            '在原始数据和模型均已就位的新实验副本中，可按下列顺序运行；不要在本轮已完成目录直接重跑：','',
            '```powershell',
            r'& .\.venv-gpu\Scripts\python.exe 整页切割/prepare_official_test.py',
            r'& .\.venv-gpu\Scripts\python.exe 整页切割/segment_official_test.py',
            r'& .\.venv-gpu\Scripts\python.exe 整页切割/official_test_recognition.py',
            r'& .\.venv-gpu\Scripts\python.exe 整页切割/evaluate_optimization.py --run 整页切割/outputs/b1_official_test_gpu_v1/b1 --gt-manifest 整页切割/data/manifests/test_pages_ready.jsonl',
            r'& .\.venv-gpu\Scripts\python.exe 整页切割/evaluate_official_test.py',
            'python 整页切割/write_official_test_report.py',
            'python 整页切割/complete_official_test.py',
            '```','',
            '报告绘图脚本另外需要 Matplotlib，本机使用已具备 Matplotlib 的原 Python 环境生成图表；识别始终使用独立 GPU 环境。当前目录中的断点恢复须显式使用 `official_test_recognition.py --resume`，并核对已记录的执行修订与模型/输入哈希；这不用于改变模型或重选参数。','',
            '本轮正式结果出现失败时只保留并分析，不利用 test 再选择阈值。后续若继续改进，应先回到 train/validation，另行标注新版本和 test 暴露事实。三人真实手写照片评估仍独立待补。']
    with (RUN/'analysis/per_writer.csv').open(encoding='utf-8-sig') as f:
        writer_rows={r['group']:r for r in csv.DictReader(f) if r['writer']=='1262'}
    sensitivity={'scope':'Post-hoc writer sensitivity only; all 253 pages remain in the primary score','writer':1262,
                 'writer_pages':5,'writer_characters':1442,'remaining_pages':248,'remaining_characters':70611,'groups':{}}
    diagnostic=['### CRNN 总体改善的集中来源','',
                'CRNN 的总体 B1 CER 低于 GT 行参考，主要由书写者 1262 的五页贡献。下表仅做事后敏感性诊断，**没有把该书写者从主成绩中删除**。','',
                '| 范围 | GT CRNN 编辑数 / CER | B1 CRNN 编辑数 / CER |','|---|---:|---:|']
    for kind in ['gt','b1']:
        for route in ['a','b']:
            name=f'{kind}_{route}';row=writer_rows[name]
            edits=int(row['edits']);n=int(row['reference_characters'])
            sensitivity['groups'][name]={'writer_edits':edits,'writer_cer':edits/n,
                'remaining_edits':m(kind,route)['edits']-edits,'remaining_cer':(m(kind,route)['edits']-edits)/(72053-n)}
    wg=sensitivity['groups']['gt_b'];wb=sensitivity['groups']['b1_b']
    diagnostic += [f'| 1262 的 5 页 /1442 字 | {wg["writer_edits"]} / {pct(wg["writer_cer"])} | {wb["writer_edits"]} / {pct(wb["writer_cer"])} |',
                   f'| 其余 248 页 /70611 字 | {wg["remaining_edits"]} / {pct(wg["remaining_cer"])} | {wb["remaining_edits"]} / {pct(wb["remaining_cer"])} |','',
                   '该书写者五页均触及冻结的 +7° 搜索边界，已检查其实际 GT/B1 行图。B1 同时改变旋转、留白和输入尺度；没有单独消融，不能把这五页减少的编辑数全部归因于某一个校正步骤，更不能宣称 B1 对每位书写者都优于 GT。CNN 在同一五页反而从 72 增至 185 次编辑，也体现了两条行内路线对输入变化的不同敏感性。','']
    gt_job=next(j for j in read_jsonl(RUN/'gt/jobs.jsonl') if '1262-P16' in j['page_id'] and j['order']==0)
    b1_job=next(j for j in read_jsonl(RUN/'b1/jobs.jsonl') if '1262-P16' in j['page_id'] and j['order']==0)
    crops=[Image.open(j['image_path']).convert('RGB') for j in [gt_job,b1_job]]
    sheet=Image.new('RGB',(max(im.width for im in crops),sum(im.height+44 for im in crops)),'white')
    draw=ImageDraw.Draw(sheet);font=font(26);y=0
    for label,im in zip(['Original GT line','B1 line after page preprocessing and extraction'],crops):
        draw.text((8,y+5),label,font=font,fill='black');sheet.paste(im,(0,y+42));y+=im.height+44
    example=RUN/'analysis/writer1262_gt_b1_line_example.png';sheet.save(example)
    diagnostic += [f'![1262 同一行的两种输入](<{example.as_posix()}>)','']
    marker=lines.index('## 6. 与历史行内测试的关系');lines[marker:marker]=diagnostic
    json_file(RUN/'analysis/writer1262_sensitivity.json',sensitivity)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,ax=plt.subplots(figsize=(8.2,4.8));x=np.arange(2);w=.3
    peak=max(m(k,r)['cer']*100 for k in ['gt','b1'] for r in ['a','b'])
    for i,(kind,label,color) in enumerate([('gt','GT lines (CUDA)','#8994a2'),('b1','B1 curved (CUDA)','#249480')]):
        values=[100*m(kind,r)['cer'] for r in ['a','b']]
        bars=ax.bar(x+(i-.5)*w,values,w,label=label,color=color)
        ax.bar_label(bars,labels=[f'{v:.2f}%' for v in values],padding=4)
    ax.set_xticks(x,['Segmentation + CNN','CRNN-CTC + LM']);ax.set_ylabel('Page CER (%) - lower is better')
    ax.set_ylim(0,max(5,peak*1.3));ax.set_title('Historical official test: 253 pages / 72,053 characters',pad=15)
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    fig.text(.08,.015,'Source: analysis/summary.json | Same-device GT/B1; no B0; previously viewed test',fontsize=8,color='#555555')
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(RUN/'analysis/cer_comparison.png',dpi=180);plt.close(fig)
    lines[lines.index('## 2. 数据范围'):lines.index('## 2. 数据范围')]=[f'![四组同页 CER](<{(RUN/"analysis/cer_comparison.png").as_posix()}>)','']
    path=ROOT/'reports/B1官方test四组实验报告_20261110.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(path)


if __name__=='__main__':main()
