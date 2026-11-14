import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch,html,difflib,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
def e(x):return html.escape(str(x))
def pct(x):return f'{100*x:.2f}%'
def table(headers,rs):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rs)+'</tbody></table></div>'
def diff(ref,pred):
 out=[]
 for tag,a,b,c,d in difflib.SequenceMatcher(None,ref,pred,autojunk=False).get_opcodes():
  out.append(e(pred[c:d]) if tag=='equal' else '<mark title="参考：'+e(ref[a:b])+'">'+(e(pred[c:d]) if c<d else '□')+'</mark>')
 return ''.join(out)
def main():
 v=read(ROOT/'results/validation_comparison.json');m=read(ROOT/'results/regression_metrics.json');old=read(PREVIOUS_V4/'results/regression_metrics.json');cfg=read(ROOT/'config.json')['decoder'];oracle=read(ROOT/'results/personal_candidate_diagnosis.json')
 fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained');names=['Validation lines','Historical pages','Personal scans','Random strings'];before=[v['baseline']['v4']['cer'],old['pages']['selected']['cer'],old['personal']['selected']['cer'],old['synthetic']['selected']['cer']];after=[v['selected']['metrics']['cer'],m['pages']['selected']['cer'],m['personal']['selected']['cer'],m['synthetic']['selected']['cer']];x=np.arange(4)
 for xx,ys,c,label in [(x-.18,before,'#9faebc','V4'),(x+.18,after,'#237b73','V5')]:
  bars=ax.bar(xx,np.array(ys)*100,width=.36,color=c,label=label);ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
 ax.set_xticks(x,names);ax.set(ylabel='Character error rate (%)',title='Frozen regression comparison (lower is better)',ylim=(0,max(before+after)*125));ax.legend(loc='upper left');ax.grid(axis='y',alpha=.15)
 (ROOT/'figures').mkdir(exist_ok=True);fig.savefig(ROOT/'figures/comparison.png',dpi=160);plt.close(fig)
 parts=['<header><p class="eyebrow">HANDWRITING OCR · V5 · 2026-11-14</p><h1>扩大候选，连接相邻行</h1><p>多视图图像评分与跨行语言模型实验。原图像网络和语言模型权重保持不变。</p><nav><a href="#results">结果</a><a href="#personal">扫描图对照</a><a href="#method">方法与选择</a><a href="#limits">限制与使用</a></nav></header><main>']
 parts.append('<div class="cards">'+''.join('<article><p>'+e(name)+'</p><strong>'+pct(b)+'</strong><small>V4 '+pct(a)+' → V5 '+pct(b)+'<br>字符错误率，越低越好</small></article>' for name,a,b in [('自然手写验证',before[0],after[0]),('历史300页',before[1],after[1]),('你们的2张扫描图',before[2],after[2])])+'</div>')
 parts.append('<section id="results"><h2>完整对比</h2><img class="chart" src="figures/comparison.png" alt="V4 and V5 comparison">')
 data=[['自然手写验证 · 1,368行',pct(v['baseline']['v4']['cer']),pct(v['baseline']['local']['cer']),'<b>'+pct(v['selected']['metrics']['cer'])+'</b>']]
 for domain,title in [('test','历史标注行 · 带页面上下文'),('pages','历史整页 · 300页'),('personal','个人扫描 · 2页'),('synthetic','随机合成字串 · 1,024行')]:data.append([title,pct(old[domain]['selected']['cer']),pct(m[domain]['local']['cer']),'<b>'+pct(m[domain]['selected']['cer'])+'</b>'])
 parts.append(table(['数据','已发布V4','V5逐行，不跨行','V5选定'],data))
 parts.append('<p>V5 标注行使用所属页面的行顺序；随机合成字串保持各行独立。只有自然手写验证集用于选参。历史测试和两张扫描图均已在以前版本观察，因此这是回归评估，不是全新独立测试。</p><p>按写者分组，验证集24名写者均有改善；这些仍是用于选参的验证数据。<a href="qa/writer_validation.json">查看逐写者统计</a>。</p>')
 changes=m['pages']['changes_vs_v4'];parts.append('<p>历史300页相对本次重算V4：'+str(changes['improved'])+'页改善、'+str(changes['worsened'])+'页退步、'+str(changes['same'])+'页相同。更早的窄字表 V2 在这些页面上曾达到1.97%，保留作历史参考。</p>')
 if after[3]>before[3]:parts.append('<p class="notice">随机字串回归退步：'+pct(before[3])+' → '+pct(after[3])+'。自然语言评分对随机字串、姓名与非常规表达仍可能误改。</p>')
 cross_audit=read(ROOT/'qa/validation_cross_changes.json')
 parts.append('<p>跨行评分在验证集中改变了 '+str(cross_audit['changed_lines'])+' 行：'+str(cross_audit['improved'])+' 行改善、'+str(cross_audit['worsened'])+' 行退步、'+str(cross_audit['same_error_count'])+' 行错误数相同。整体改善不代表每一处改写都正确。</p><p><a href="results/regression_metrics.json">完整指标</a> · <a href="results/validation_comparison.json">验证与跨行消融</a> · <a href="results/local_selection.json">图像融合选参</a> · <a href="qa/validation_cross_changes.json">跨行修改明细</a></p></section>')
 parts.append('<section id="personal"><h2>你们的扫描图：逐行检查</h2><p>橙色标出与原始TXT不同的部分；□表示漏字。既展示改善，也保留新增错误。</p>')
 lines=rows(ROOT/'results/personal_line_predictions.jsonl');pages=rows(ROOT/'results/personal_evaluation.jsonl')
 for p in pages:
  page=p['id'];refs=[''.join(t.split()) for t in (PERSONAL/(page+'.txt')).read_text(encoding='utf-8').splitlines() if t.strip()];rs=sorted([r for r in lines if r['page']==page],key=lambda r:r['line_index'])
  parts.append('<article class="page"><h3>'+page+' · '+str(p['v4_edits']['distance'])+' → '+str(p['selected_edits']['distance'])+'处错误</h3><p><a href="personal/'+page+'/original.jpg">原图</a> · <a href="personal/'+page+'/line_detection.png">分行图</a> · <a href="personal/'+page+'/selected.txt">V5文本</a> · <a href="personal/'+page+'/local.txt">不跨行结果</a> · <a href="personal/'+page+'/v4.txt">V4文本</a></p>')
  parts.append(table(['行','图像与结果'],[[str(i+1),'<img class="line-image" src="personal/'+page+'/line_'+f'{i:02d}'+'.png" alt="'+page+' line '+str(i+1)+'"><p class="ref">参考：'+e(refs[i])+'</p><p>V4：'+diff(refs[i],r['v4'])+'</p><p>V5逐行：'+diff(refs[i],r['local'])+'</p><p class="new">V5选定：'+diff(refs[i],r['selected'])+'</p>'] for i,r in enumerate(rs)])+'</article>')
 parts.append('<p>总计 '+str(m['personal']['selected']['distance'])+' / '+str(m['personal']['selected']['reference_chars'])+' 字错误；去除标点后的错误率 '+pct(m['personal']['without_punctuation']['selected']['cer'])+'。</p><p>用参考答案事后为每行挑选最佳候选，错误下限从 V4 的 '+str(oracle['v4_floor'])+' 降到 V5 的 '+str(oracle['v5_floor'])+'。这只衡量候选覆盖，不能作为真实识别成绩。</p></section>')
 local=cfg['local'];cross=cfg['cross'];mode={'base':'只用原始比例的图像概率','prob50':'原图50%、两种变形各25%的概率混合','prob33':'三个视图等权概率混合','log50':'原图50%、两种变形各25%的对数概率平均','log33':'三个视图等权对数概率平均'}[local['optical']]
 parts.append('<section id="method"><h2>方法与冻结参数</h2>'+table(['项目','本版设置'],[
  ['候选覆盖','同一行使用宽度1.00、0.75、1.25；每帧12个非空候选；束宽32；保留原V4候选。'],
  ['图像评分',mode+'；相对V4每处修改代价 '+str(local['change_penalty'])+('；仅使用原V4候选作为回退方案' if local.get('v4_only') else '')+'。'],
  ['语言评分','复用V4训练的GRU与三元模型；原LM权重0.3、GRU权重0.4；本轮不新增训练语料、不重训权重。'],
  ['跨行模型','每行保留12个局部最佳候选，上一行最后24字作为条件；通过动态规划联合选择各行，后行分数可以影响前行候选的选择。'],
  ['选定跨行参数','条件评分修正权重 '+str(cross['weight'])+'；相对逐行结果每处额外修改代价 '+str(cross['change_penalty'])+'。'],
  ['选择协议','先比较16个局部方案，再比较12组跨行参数；同一批24名验证写者、1368行；先冻结，再复测。'],
  ['对照控制','保持行切分、图像模型权重与语言模型权重不变；所有候选从图像产生，个人TXT不参与选参。'],
 ])+'<p><a href="results/selection_protocol.json">预定参数网格</a> · <a href="results/frozen.json">冻结记录与哈希</a> · <a href="qa/engine_checks.json">跨行评分与动态规划检查</a></p></section>')
 timing=read(ROOT/'qa/cli_input_parity.json')['times_seconds']
 parts.append('<section id="limits"><h2>使用方法与边界</h2><p>双击 <b>recognize_page.bat</b>，选择单栏扫描图，结果保存至 user_predictions。程序依赖同级 hwdb21_crnn_expanded 和 hwdb21_context_v4 中的模型，请保留这两个目录。旧版本均未覆盖。</p><p>多视图和更宽搜索会增加推理成本。本次两张扫描图的完整识别分别耗时 '+f"{timing['page1']:.1f}"+' 秒和 '+f"{timing['page2']:.1f}"+' 秒（不含模型加载，后台同时运行回归评估；这不是专门的速度基准）。跨行评分要求阅读顺序正确，暂未验证多栏、表格或任意拍摄角度；语言模型仍可能改错姓名、数字和罕见表达。源TXT中的全半角逗号与“翻羽转”按原样保留，未为获得更好分数修改答案。</p><p>本版沿用V4的公开百科、教材语料模型；来源与许可详见其 corpus/sources.json 和README。此次没有下载新数据。</p><p><a href="README_使用说明.txt">使用说明</a> · <a href="qa/final_checks.json">最终校验</a></p></section></main>')
 css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f2f6f7;color:#18394a;font:16px/1.7 "Segoe UI","Microsoft YaHei",sans-serif}header{padding:46px max(22px,calc((100vw - 1180px)/2));background:#153e49;color:white}h1{font-size:36px;margin:10px 0;line-height:1.35}h2{font-size:25px;margin:0 0 18px}h3{font-size:21px}.eyebrow{font-size:12px;letter-spacing:2px;color:#b0e4d6}nav{display:flex;gap:24px;flex-wrap:wrap;margin-top:24px}a{color:#19766e;text-underline-offset:3px}header a{color:#c2eee5}main{max-width:1220px;margin:auto;padding:28px 20px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-bottom:25px}.cards article,section{padding:25px;background:white;border:1px solid #d7e3e7;border-radius:12px}.cards strong{display:block;font-size:38px;color:#14766a}.cards small{display:block;color:#58737d}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:15px;margin:14px 0}th,td{padding:14px 16px;vertical-align:top;text-align:left;border-bottom:1px solid #dce7e9}th{background:#edf5f4}td:first-child{white-space:nowrap}section{margin-bottom:24px}p{overflow-wrap:anywhere}.chart{width:100%;height:auto}.line-image{display:block;max-width:100%;max-height:100px;object-fit:contain;object-position:left}.ref{color:#6c8088}.new{font-weight:600;color:#12665d}mark{background:#ffe5be;color:#803f04;border-radius:2px}.page{border-top:2px solid #e4edee;margin-top:20px;padding-top:10px}.notice{padding:14px;background:#fff5e8;border-left:3px solid #d39537}@media(max-width:700px){header{padding:30px 22px}h1{font-size:28px}.cards{grid-template-columns:1fr}main{padding:16px 12px}section{padding:20px 13px}th,td{padding:10px 8px}nav{gap:14px}}'''
 (ROOT/'HWDB_Context_V5_results.html').write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HWDB V5 · 多视图与跨行优化</title><style>'+css+'</style></head><body>'+''.join(parts)+'</body></html>',encoding='utf-8')
 (ROOT/'README_使用说明.txt').write_text('V5 多视图与跨行识别\n\n报告：HWDB_Context_V5_results.html\n识别入口：recognize_page.bat；默认单栏整页扫描图。\n推理使用本目录 models/ 中的原有权重；批量实验通过 HWDB_PROJECT_DIR 指定本地数据。\n运行环境见 README.rst。没有重训或覆盖旧模型。\n\n参数：'+json.dumps(cfg,ensure_ascii=False)+'\n\n复现实验：generate.py val → pipeline.py → run_regression.py → build_report.py → verify.py。\nCLI：python predict_page.py IMAGE --output OUTPUT；--cpu；--greedy。\n\n个人扫描：'+pct(old['personal']['selected']['cer'])+' → '+pct(m['personal']['selected']['cer'])+'\n历史300页：'+pct(old['pages']['selected']['cer'])+' → '+pct(m['pages']['selected']['cer'])+'\n这些是历史回归样本，不是新独立测试集。个人TXT未参与调参。\n模型来源与许可沿用V3/V4；不要上传个人图片或完整数据集。\n',encoding='utf-8')
 (ROOT/'recognize_page.bat').write_text('@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0"\r\nset PYTHONIOENCODING=utf-8\r\n"D:\\Anaconda\\python.exe" predict_page.py %*\r\nif errorlevel 1 pause\r\n',encoding='utf-8')
 (ROOT/'.gitignore').write_text('cache/\noutputs/\npersonal/\nuser_predictions/\n__pycache__/\n*.log\n',encoding='utf-8');print('Report built',flush=True)
if __name__=='__main__':main()
