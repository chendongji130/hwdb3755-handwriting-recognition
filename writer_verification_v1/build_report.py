"""Rebuild the shareable results report from numeric records, without image datasets."""
from pathlib import Path
import html,json

ROOT=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def pct(x):return f'{x*100:.2f}%'
STYLE='''body{max-width:1100px;margin:35px auto;padding:0 20px;background:#f3f6fa;color:#203449;font:16px/1.8 "Microsoft YaHei",sans-serif}section{background:white;border:1px solid #dce4ee;border-radius:12px;padding:24px;margin:20px 0}h1{font-size:30px}h2{font-size:22px}table{width:100%;border-collapse:collapse}th,td{padding:10px;text-align:left;border-bottom:1px solid #e1e7ef}.scroll{overflow-x:auto}.notice{background:#fff4dc;border-left:5px solid #c28326;padding:18px}img{max-width:100%}a{color:#12699c}.note{color:#54677a;font-size:14px}@media(max-width:600px){section{padding:14px}body{padding:0 10px}th,td{padding:8px 5px}h1{font-size:25px}}'''
def document(title,body):return f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{STYLE}</style><h1>{title}</h1>{body}</html>'

def main():
    metrics=read(ROOT/'results/metrics.json');m=metrics['test'];config=read(ROOT/'config.json')
    external=ROOT/'external_tests/another_20261120';s=read(external/'summary.json');pred=read(external/'predictions.json')
    selected=read(ROOT/'results/selection.json')
    original_rows=''.join(f'<tr><td>{label}</td><td>{metrics[key]["target_samples"]}</td><td>{metrics[key]["other_samples"]}</td><td>{pct(metrics[key]["balanced_accuracy"])}</td><td>{pct(metrics[key]["target_recall"])}</td><td>{pct(metrics[key]["other_rejection_rate"])}</td></tr>' for key,label in [('train_original','训练原样本'),('validation','验证'),('test','原测试')])
    char_rows=''.join(f'<tr><td>{c}</td><td>{v["target_count"]}/{v["count"]}</td><td>{v["other_count"]}/{v["count"]}</td><td>{v["mean_target_score"]:.4f}</td></tr>' for c,v in s['per_character'].items())
    candidates=''.join(f'<tr><td>{r["C"]:g}</td><td>{pct(r["validation"]["balanced_accuracy"])}</td><td>{r["validation"]["log_loss"]:.5f}</td></tr>' for r in selected['candidates'])
    errors=[r for r in pred if not r['correct']]
    error_text='、'.join(f'第{r["row"]}行“{r["character"]}”' for r in errors)
    external_table=f'<div class="scroll"><table><tr><th>字</th><th>本人正确接受</th><th>错误拒绝</th><th>平均本人分数</th></tr>{char_rows}</table></div>'
    body=f'''<p>2026-11-20 · 我、成、学、家、道 · 目标写者 A / 其他写者</p>
<div class="notice"><b>原测试与新纸页测试分别报告。</b>原正样本的训练、验证、测试来自同一张纸；新增 another.jpg 来自本人另一张纸。新页没有其他写者样本，不能计算真实条件下的其他人误接受率。</div>
<section><h2>当前结论</h2><p>原测试平衡准确率 <b>{pct(m['balanced_accuracy'])}</b>；本人接受 <b>19/20</b>，其他人拒绝 <b>297/300</b>。</p><p>新纸页本人正确接受率 <b>{pct(s['accuracy'])}（16/20）</b>，错误拒绝率 <b>{pct(s['target_false_rejection_rate'])}（4/20）</b>。保持原权重和 0.5 阈值，未用新页训练。</p></section>
<section><h2>原训练与测试</h2><div class="scroll"><table><tr><th>集合</th><th>本人字</th><th>其他人字</th><th>平衡准确率</th><th>本人接受率</th><th>其他人拒绝率</th></tr>{original_rows}</table></div><p>本人 100 个字按纸面行划为 60/20/20；CASIA 1499 个字按 216/24/60 位写者隔离。写者类别与采集来源存在关联。原测试普通准确率 {pct(m['accuracy'])}，其他人误接受率 {pct(m['false_accept_rate'])}。</p><img src="figures/test_metrics.png" alt="原测试混淆矩阵与分数分布"></section>
<section><h2>本人新纸页：another</h2>{external_table}<p>误拒字为：{error_text}。本次每字只有 4 个样本，20 字均来自同一张纸。</p><p>真实写者标签在预测保存后由用户确认。逐张与批量推理的 20 个判断一致；模型及阈值保持原样。</p><p><a href="external_tests/another_20261120/Another_writer_test_results.html">查看 20 个字的数值明细</a> · <a href="external_tests/another_20261120/summary.json">新页汇总 JSON</a></p></section>
<section><h2>模型与选择方法</h2><p>冻结 3755 类 CharacterCNN，输出 512 维特征；StandardScaler 与带类别平衡权重的 LogisticRegression 仅拟合训练数据。每张训练图包含原图及 4 次轻微增强，共 5695 个视图。阈值固定 0.5，C={config['selected_C']:g}。</p><p>按验证集平衡准确率、对数损失和较小 C 依次选择；冻结模型后打开原测试集。分数未独立校准，不能当作可信身份概率。</p><div class="scroll"><table><tr><th>C</th><th>验证平衡准确率</th><th>验证对数损失</th></tr>{candidates}</table></div></section>
<section><h2>仓库交付范围</h2><p>包含推理与训练代码、冻结 CNN、分类头、训练与外部测试数值结果；原始 GNT、个人扫描、单字图、像素与特征缓存均不包含。统计图可独立显示。</p><p><a href="README.rst">使用与复现说明</a> · <a href="models/sha256.json">模型校验值</a> · <a href="results/metrics.json">完整训练指标</a> · <a href="results/verification.json">原测试验证记录</a></p><p class="note">后续需增加独立书写纸页，以及同设备采集的其他写者。重训后的结果应在另留的新测试页上报告。</p></section>'''
    (ROOT/'Writer_Verification_V1_results.html').write_text(document('单人字迹验证 V1 · 当前结果',body),encoding='utf-8')
    lines=''.join(f'<tr><td>{r["row"]}</td><td>{html.escape(r["character"])}</td><td>{r["target_score"]:.6f}</td><td>{"本人" if r["predicted"]=="target_A" else "其他人"}</td><td>{"正确" if r["correct"] else "误拒"}</td></tr>' for r in pred)
    detailed=f'''<p>2026-11-20 · 用户确认整张由本人书写 · 原模型阈值 0.5</p><section><h2>本人正确接受率 {pct(s['accuracy'])}</h2><p>16/20 正确接受；4/20 错误拒绝。多数投票倾向本人；不把票数比例解释成身份概率。本次仅有本人样本。</p>{external_table}</section><section><h2>逐字预测</h2><div class="scroll"><table><tr><th>行</th><th>字</th><th>本人分数</th><th>判断</th><th>结果</th></tr>{lines}</table></div></section><section><p>原图及切分图片保留在本地，未上传 GitHub。分数、判定和错误全部保留；真实标签在预测完成后登记。</p><p><a href="summary.json">汇总数据</a> · <a href="predictions.json">全部预测</a> · <a href="ground_truth_confirmation.json">真实标签确认记录</a> · <a href="../../Writer_Verification_V1_results.html">返回总报告</a></p></section>'''
    (external/'Another_writer_test_results.html').write_text(document('another 新纸页测试',detailed),encoding='utf-8')
    print('Built two reports from numeric records; no input image dataset required.')

if __name__=='__main__':main()
