"""Create readable figures and an executed result notebook from the saved full-class run."""
from pathlib import Path
import json,csv,importlib.metadata,os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from data_io import load_split

ROOT=Path(__file__).resolve().parent
def main():
    metrics=json.loads((ROOT/'results/metrics.json').read_text())
    config=json.loads((ROOT/'results/config.json').read_text())
    audit=json.loads((ROOT/'data_audit.json').read_text(encoding='utf-8'))
    classes=json.loads((ROOT/'classes.json').read_text(encoding='utf-8'))['characters']
    history=list(csv.DictReader((ROOT/'results/history.csv').open(encoding='utf-8')))
    font_path=Path(os.environ.get('HWDB_FONT','C:/Windows/Fonts/msyh.ttc'))
    font=FontProperties(fname=str(font_path),size=10) if font_path.is_file() else FontProperties(family=['Noto Sans CJK SC','DejaVu Sans'],size=10)
    epochs=[int(row['epoch']) for row in history]
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for key,title in [('train_accuracy_augmented','Train (augmented)'),('val_accuracy','Validation (unseen writers)')]:axs[0].plot(epochs,[float(r[key]) for r in history],label=title)
    for key,title in [('train_loss_smoothed','Train (label smoothing)'),('val_loss','Validation (plain CE)')]:axs[1].plot(epochs,[float(r[key]) for r in history],label=title)
    for ax in axs:ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend(fontsize=8);ax.axvline(metrics['selected_epoch'],color='gray',ls=':',alpha=.6)
    axs[0].set_ylabel('Top-1 accuracy');axs[1].set_ylabel('Loss (train/validation definitions differ)')
    fig.suptitle('CASIA-HWDB1.1 | all 3,755 classes | fine-tuning from 500 classes');fig.tight_layout()
    fig.savefig(ROOT/'figures/training_curves.png',dpi=160);plt.close(fig)
    data=load_split('test');images=data['images'];true=data['labels'];writers=data['writers']
    with np.load(ROOT/'results/test_details.npz') as details:pred=details['predicted'];scores=details['scores'];top5=details['top5_indices']
    assert len(pred)==metrics['test_samples'] and abs((pred==true).mean()-metrics['test_top1_accuracy'])<1e-12
    groups={}
    for name,mask in [('original_500_classes',true<500),('additional_3255_classes',true>=500)]:
        groups[name]={'samples':int(mask.sum()),'top1':float((pred[mask]==true[mask]).mean()),'top5':float((top5[mask]==true[mask,None]).any(1).mean())}
    (ROOT/'results/class_group_metrics.json').write_text(json.dumps(groups,indent=2),encoding='utf-8')
    rng=np.random.default_rng(2026);correct=np.flatnonzero(pred==true);errors=np.flatnonzero(pred!=true)
    selected=np.concatenate([rng.choice(correct,min(12,len(correct)),replace=False),rng.choice(errors,min(12,len(errors)),replace=False)])
    fig,axs=plt.subplots(4,6,figsize=(12,8))
    for ax,i in zip(axs.flat,selected):
        ax.imshow(255-images[i],cmap='gray',vmin=0,vmax=255);ax.axis('off')
        ax.set_title(f'True: {classes[true[i]]}  Pred: {classes[pred[i]]}\nWriter {writers[i]} | {scores[i]:.1%}',fontproperties=font,color='#166534' if pred[i]==true[i] else '#b91c1c')
    for ax in list(axs.flat)[len(selected):]:ax.axis('off')
    fig.suptitle('Official test set | 12 correct + 12 errors (seeded selection)',fontsize=13);fig.tight_layout()
    fig.savefig(ROOT/'figures/test_examples.png',dpi=160);plt.close(fig)
    cm=np.load(ROOT/'results/confusion_matrix.npy');np.fill_diagonal(cm,0);flat=cm.ravel()
    top=np.argpartition(flat,-15)[-15:];top=top[np.argsort(flat[top])[::-1]]
    pairs=[(int(i//3755),int(i%3755),int(flat[i])) for i in top if flat[i]>0]
    fig,ax=plt.subplots(figsize=(9,5));ax.barh(range(len(pairs)),[n for _,_,n in pairs],color='#537fa8')
    ax.set_yticks(range(len(pairs)),[classes[a]+' → '+classes[b] for a,b,_ in pairs],fontproperties=font);ax.invert_yaxis()
    ax.set_xlabel('Number of errors');ax.set_title('Most frequent test confusions (true → predicted)');fig.tight_layout()
    fig.savefig(ROOT/'figures/top_confusions.png',dpi=160);plt.close(fig)
    cells=[nbformat.v4.new_markdown_cell('# CASIA-HWDB1.1：3,755 类汉字图片识别\n\n本 notebook 汇总已完成的 GPU 训练结果，原始训练代码为 `train.py`，逐轮日志在 `logs/train.log`。覆盖 GB2312 全部 3,755 个一级汉字，不包含数字、标点或所有 Unicode 汉字。'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT=Path.cwd()\naudit=json.loads((ROOT/'data_audit.json').read_text(encoding='utf-8'))\ndisplay(pd.DataFrame(audit['splits']).T)\nassert all(not set(audit['writer_split'][a]) & set(audit['writer_split'][b]) for a,b in [('train','val'),('train','test'),('val','test')])\nprint('Writer splits are disjoint and match the 500-class pretraining split.')"),
        nbformat.v4.new_markdown_cell('## 初始化与训练\n\n使用已选定的 500 类模型初始化卷积特征、512 维分类头隐藏层，以及对应的前 500 个输出行；新增 3,255 行随机初始化。所有层继续训练，优化器和学习率调度重新开始。保持 64×64 灰度预处理和轻微仿射增强，不做翻转。'),
        nbformat.v4.new_code_cell("config=json.loads((ROOT/'results/config.json').read_text())\ndisplay(config)\ndisplay(pd.read_csv(ROOT/'results/history.csv'))\ndisplay(Image(filename=str(ROOT/'figures/training_curves.png')))"),
        nbformat.v4.new_markdown_cell('## 最终测试\n\n依据验证集 top-1 准确率选择 checkpoint，再评估全部官方测试样本。本次参数与 checkpoint 选择未使用测试得分。此前 500 类实验已评估同一测试集的 500 类子集，因此此处不把整个项目过程描述成从未查看过测试数据。预训练与本次训练的书写者划分完全相同。'),
        nbformat.v4.new_code_cell("metrics=json.loads((ROOT/'results/metrics.json').read_text())\ndisplay(metrics)\ndisplay(pd.DataFrame(json.loads((ROOT/'results/class_group_metrics.json').read_text())).T)\ndisplay(Image(filename=str(ROOT/'figures/test_examples.png')))\ndisplay(Image(filename=str(ROOT/'figures/top_confusions.png')))\ndisplay(pd.read_csv(ROOT/'results/per_class_metrics.csv').head(15))"),
        nbformat.v4.new_markdown_cell('## 单张图片预测\n\n运行 `python predict.py your_character.png` 返回前五个候选字。输入应为裁切好的单个深色汉字和浅色背景。整句、整页需要额外检测/切分；当前没有未知字拒识功能。扫描数据上的准确率不代表手机照片准确率。')]
    notebook=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    NotebookClient(notebook,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(notebook,ROOT/'HWDB3755_results.ipynb')
    body,_=HTMLExporter().from_notebook_node(notebook);(ROOT/'HWDB3755_results.html').write_text(body,encoding='utf-8')
    versions={p:importlib.metadata.version(p) for p in ['torch','numpy','Pillow','matplotlib','pandas','ipykernel','nbformat','nbclient','nbconvert']}
    (ROOT/'requirements.txt').write_text('\n'.join(f'{p}=={v}' for p,v in versions.items())+'\n',encoding='utf-8')
    readme=f'''CASIA-HWDB1.1：3,755 类汉字图片识别

范围：GB2312 全部 3,755 个一级汉字，类别映射见 classes.json。
训练 / 验证 / 测试：{audit['splits']['train']['samples']} / {audit['splits']['val']['samples']} / {audit['splits']['test']['samples']} 张。
书写者：216 / 24 / 60 人，三组不重叠，与 500 类预训练保持完全一致。
从已选定的 500 类模型初始化共享层及原有输出行；3,255 个新增输出行随机初始化。全部参数继续训练。
总参数：{config['parameters']:,}。最终完成 {metrics['epochs_completed']} 轮，训练及逐轮验证耗时 {metrics['total_train_validation_seconds']/60:.2f} 分钟。
最佳轮次：{metrics['selected_epoch']}；验证 top-1：{metrics['validation_accuracy']:.4%}。
官方测试 top-1：{metrics['test_top1_accuracy']:.4%}；top-5：{metrics['test_top5_accuracy']:.4%}；macro F1：{metrics['test_macro_f1']:.6f}。
新增 3,255 类子集 top-1：{groups['additional_3255_classes']['top1']:.4%}（来自同一次 3,755 类预测，不限制候选类别）。

查看结果：HWDB3755_results.html 或 HWDB3755_results.ipynb（已执行输出）。
最佳模型：models/best.pt；最后训练断点：models/last.pt。
初始化来源：models/initial_500.pt；初始化验证记录：results/initialization.json。
日志：logs/train.log；逐轮结果：results/history.csv。
完整逐图预测：results/test_predictions.csv；前五类得分：results/test_details.npz。
曲线、预测图、常见混淆：figures/。每类结果：results/per_class_metrics.csv。

在此文件夹打开 PowerShell：
& 'D:\\Anaconda\\python.exe' predict.py examples/class_1000.png
& 'D:\\Anaconda\\python.exe' predict.py '你的单字图片.png'
加 --cpu 可强制 CPU 推理。输入应为浅色背景上的单个深色汉字。

处理流程：保持长宽比缩至不超过 56×56，居中补白到 64×64，反色，除以 255。训练与推理共用 preprocessing.py。
此模型不识别整句/整页，也没有未知字拒识功能。手机拍照需另做实际测试；softmax 得分不是经过校准的正确概率。

复现：先 prepare_data.py，再 train.py，最后 build_outputs.py。原始 GNT 包位于 E:\\neural\\proj\\hwdb_gnt。
data/ 保存原始 uint8 像素流和元数据，用 data_io.load_split 读取。无须重新解压全部原始大图。
train.py 自动续训 last.pt；另做全新实验请使用新目录，避免混入当前断点。
固定随机种子 2026；GPU 算子不保证跨环境逐位一致。
PyTorch {config['torch']}，CUDA {config['cuda']}，Python {config['python']}，RTX 5070 Ti。

测试约定：本次仅依据验证集选择模型，训练完成后评估官方测试集。之前的 500 类实验已评估其测试子集；该结果未用于本次参数或 checkpoint 选择。
原始数据：https://nlpr.ia.ac.cn/databases/handwriting/Download.html
manifest.json 保存交付文件的 SHA-256。
'''
    (ROOT/'README_使用说明.txt').write_text(readme,encoding='utf-8')
    print('Figures and executed result notebook saved.',flush=True)
if __name__=='__main__':main()
