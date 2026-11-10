"""B1 page -> ordered lines -> frozen CNN and CRNN-CTC+LM. No GT required."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from page_optimization import optimize_page,transform_points
from prepare_page_manifest import ROOT,require,sha256,read_jsonl
from prepare_pages import json_file as write_once,jsonl_file
from recognize_pages import load_engine,provenance,to_json
from release_data import font,validate_models


def save(path,value):
    for attempt in range(20):
        try:write_once(path,value);return
        except PermissionError:
            if attempt==19:raise
            time.sleep(min(.5,.025*(attempt+1)))


def prepare(image,output,config_path):
    image=image.resolve();output=output.resolve()
    require(image.is_file(),'Input image does not exist')
    require(not output.exists() or not any(output.iterdir()),'Use a new/empty output folder')
    config=json.loads(config_path.read_text(encoding='utf-8'))
    result=optimize_page(image,'curved',config)
    require(result['status'] in ['ok','blank'],'Detector did not yield usable input')
    output.mkdir(parents=True,exist_ok=True)
    page_id='page--'+sha256(image)[:24];jobs=[];lines=[]
    Image.fromarray(result['working']).save(output/'working_page.png')
    for line in result['lines']:
        path=output/'lines'/f'line_{line.order:03d}.png';path.parent.mkdir(exist_ok=True)
        line.image.save(path)
        mask_path=None
        if line.mask is not None:
            mask_path=path.with_name(path.stem+'_mask.png');Image.fromarray(line.mask.astype(np.uint8)*255).save(mask_path)
        job={'job_id':f'{page_id}--b1--{line.order:03d}','page_id':page_id,'order':line.order,
             'image_path':str(path),'image_sha256':sha256(path),'crop_to_page':line.crop_to_page}
        jobs.append(job);lines.append({**job,'bbox_xyxy':line.bbox,'polygon':line.polygon,
                                      'working_bbox':line.working_bbox,'mask_path':str(mask_path) if mask_path else None})
    jsonl_file(output/'jobs.jsonl',jobs)
    save(output/'page.json',{'algorithm':'B1_curved','page_id':page_id,'image_sha256':sha256(image),
                            'status':result['status'],'lines':lines,'work_to_page':result['work_to_page'].tolist(),
                            'diagnostics':result['diagnostics'],'config':config,
                            'detector_sha256':sha256(ROOT/'page_optimization.py')})
    with Image.open(image) as source:preview=source.convert('RGB')
    draw=ImageDraw.Draw(preview)
    for line in lines:
        pts=[tuple(p) for p in line['polygon']];draw.line(pts+[pts[0]],fill=(0,150,40),width=4)
        draw.text(pts[0],str(line['order']+1),font=font(28),fill=(0,50,200))
    preview.thumbnail((1200,1600));preview.save(output/'page_preview.png')
    print(f'B1 extracted {len(lines)} lines; preview: {output/"page_preview.png"}',flush=True)


def worker(output,route,device,model_root):
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    if device=='cuda':require(torch.cuda.is_available(),'CUDA is unavailable in this Python environment')
    jobs=read_jsonl(output/'jobs.jsonl');folder=output/f'route_{route}';folder.mkdir(exist_ok=False)
    validate_models(model_root,[route])
    receipt=provenance(route,model_root,device,'beam_lm',4)
    receipt.update({'entry_sha256':sha256(Path(__file__)),'model_root':str(model_root),'input_jobs_sha256':sha256(output/'jobs.jsonl')})
    save(folder/'provenance.json',receipt)
    engine=load_engine(route,model_root,device,'beam_lm') if jobs else None
    torch.set_num_threads(4);records=[]
    for job in jobs:
        require(sha256(Path(job['image_path']))==job['image_sha256'],'Input crop changed')
        raw=engine.recognize_line(Path(job['image_path']),line_id=job['job_id'])
        record={'job':job,'text':raw['text'],'raw':to_json(raw)}
        if route=='a':
            record['character_polygons_page']=[transform_points([[a,b],[c,b],[c,d],[a,d]],job['crop_to_page']).tolist() for a,b,c,d in raw['boxes']]
        records.append(record)
    jsonl_file(folder/'line_predictions.jsonl',records)
    texts=[r['text'] for r in records]
    (folder/'page.txt').write_text('\n'.join(texts)+'\n',encoding='utf-8')
    save(folder/'page.json',{'text':''.join(texts),'line_texts':texts,'lines':len(texts),'device':device,'route':route})
    save(folder/'status.json',{'status':'PASS','lines':len(records),'device':device})
    print(f'Route {route} complete: {folder/"page.txt"}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/b1.json')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--routes',nargs='+',choices=['a','b'],default=['a','b'])
    parser.add_argument('--recognizer-root',type=Path,default=ROOT.parent,help='Repository root containing segmentation/ and crnn_ctc/')
    parser.add_argument('--segment-only',action='store_true',help='Only extract B1 lines; no models or PyTorch needed')
    parser.add_argument('--worker',choices=['a','b'],help=argparse.SUPPRESS)
    args=parser.parse_args();output=args.output.resolve()
    if args.worker:
        worker(output,args.worker,args.device,args.recognizer_root.resolve());return
    require(args.image is not None,'--image is required')
    require(len(set(args.routes))==len(args.routes),'Duplicate routes')
    prepare(args.image,output,args.config)
    if args.segment_only:return
    import torch
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    for route in args.routes:
        cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',route,'--output',str(output),
             '--device',device,'--recognizer-root',str(args.recognizer_root.resolve())]
        log_path=output/f'route_{route}.log'
        with log_path.open('w',encoding='utf-8') as log:
            completed=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if completed.returncode:
            raise RuntimeError(f'Route {route} failed; see {log_path}')
        print(f'Route {route} complete: {output/f"route_{route}/page.txt"}',flush=True)


if __name__=='__main__':main()
