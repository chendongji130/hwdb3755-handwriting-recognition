"""Recognize an upright single-column handwritten page from image pixels."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch
from pathlib import Path
import argparse,json,time,sys,html,webbrowser
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from segment import detect_lines
from recognizer import LineRecognizer

ROOT=Path(__file__).resolve().parent

def overlay(result):
    im=Image.fromarray(result['image']).convert('RGB');d=ImageDraw.Draw(im)
    colors=['#1769aa','#de6f22','#138660','#883daa']
    for i,line in enumerate(result['lines']):
        color=colors[i%len(colors)];a,b,c,e=line['box']
        d.line([tuple(p) for p in line['polygon']]+[tuple(line['polygon'][0])],fill=color,width=3)
        d.rectangle((a,b,c,e),outline=color,width=2)
        d.rectangle((a-2,b-22,a+42,b),fill=color);d.text((a,b-20),str(i+1),fill='white',font_size=18)
    return im

def predict(image,recognizer,config):
    start=time.perf_counter();result=detect_lines(image,config)
    predictions=recognizer.predict_lines([line['image'] for line in result['lines']])
    for line,pred in zip(result['lines'],predictions):
        line.update({k:v for k,v in pred.items() if k!='id'})
    result['seconds']=time.perf_counter()-start
    result['paragraph']='\n'.join(l['prediction'] for l in result['lines'])
    result['greedy_paragraph']='\n'.join(l['greedy'] for l in result['lines'])
    result['config']=config
    return result

def save_prediction(result,out):
    out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(result['image']).save(out/'deskewed.png');overlay(result).save(out/'line_detection.png')
    for i,line in enumerate(result['lines']):Image.fromarray(line['image']).save(out/f'line_{i:02d}.png')
    record={k:v for k,v in result.items() if k not in ['image','lines']}
    record['lines']=[{k:v for k,v in l.items() if k!='image'} for l in result['lines']]
    record['scope']='Upright single-column pages; photo robustness not validated'
    (out/'prediction.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'prediction.txt').write_text(result['paragraph'],encoding='utf-8')
    (out/'greedy_prediction.txt').write_text(result['greedy_paragraph'],encoding='utf-8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>整页手写文字识别</title><style>body{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:1400px;margin:32px auto;padding:0 24px;background:#f5f7fa;color:#183247}main{display:grid;grid-template-columns:1fr 1fr;gap:24px}img{width:100%;background:white}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.9 Microsoft YaHei,sans-serif;background:white;padding:24px}a{color:#1769aa}@media(max-width:800px){main{grid-template-columns:1fr}}</style>
<h1>整页手写文字识别 · 跨行优化版 V5</h1><p>自动分行 → 多视图识别 → 跨行上下文解码。语言模型可能改变姓名、数字等内容，结果请对照原图校对。</p>
<p><a href="prediction.txt" download>下载识别文本</a> · <a href="greedy_prediction.txt">查看未加语言模型的结果</a> · <a href="prediction.json">查看详细结果</a></p><main><img src="line_detection.png" alt="分行和阅读顺序"><pre>'''+html.escape(result['paragraph'])+'</pre></main></html>'
    (out/'result.html').write_text(page,encoding='utf-8')
    return record

def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('image',type=Path,nargs='?')
    ap.add_argument('--output',type=Path,default=ROOT/'user_predictions');ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--greedy',action='store_true',help='Disable context decoding for comparison')
    args=ap.parse_args();interactive=args.image is None
    if interactive:
        import tkinter as tk
        from tkinter import filedialog
        root=tk.Tk();root.withdraw()
        choice=filedialog.askopenfilename(title='选择单栏手写文字图片',filetypes=[('图片','*.png *.jpg *.jpeg *.bmp *.tif *.tiff'),('全部文件','*.*')])
        root.destroy()
        if not choice:return
        args.image=Path(choice)
    config=json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    if args.greedy:config['decoder']={'mode':'greedy','lm_weight':0.}
    with Image.open(args.image) as im:array=np.asarray(ImageOps.exif_transpose(im).convert('L'))
    recognizer=LineRecognizer('cpu' if args.cpu else None,config['decoder']);result=predict(array,recognizer,config)
    result['input']=str(args.image.resolve());record=save_prediction(result,args.output/args.image.stem)
    print(json.dumps({'output':str((args.output/args.image.stem).resolve()),'lines':len(record['lines']),
                      'seconds':record['seconds'],'paragraph':record['paragraph']},ensure_ascii=False,indent=2))
    if interactive:webbrowser.open((args.output/args.image.stem/'result.html').resolve().as_uri())

if __name__=='__main__':main()
