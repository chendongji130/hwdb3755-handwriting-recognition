"""Small B1 recognition experiments; frozen native recognizers, affine-aware output."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone

from page_optimization import transform_points
from prepare_page_manifest import ROOT,read_jsonl,sha256,require
from prepare_pages import json_file,jsonl_file
from recognize_pages import load_engine,provenance,to_json,VENDOR


def worker(run,route,cache_run,page_stems,device='cpu'):
    started_at=datetime.now(timezone.utc).isoformat();worker_started=time.perf_counter()
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    jobs=read_jsonl(run/'jobs.jsonl')
    if page_stems:jobs=[j for j in jobs if j['page_id'].split('--')[1] in page_stems]
    pages=[p['page_id'] for p in read_jsonl(run/'page_predictions.jsonl') if not page_stems or p['page_id'].split('--')[1] in page_stems]
    require(pages,'No pages selected')
    require(all(set(j)=={'job_id','order','image_path','image_sha256','crop_to_page','page_id'} for j in jobs),'GT-free jobs required')
    if device=='cuda':require(torch.cuda.is_available(),'CUDA unavailable in this Python environment')
    native=provenance(route,VENDOR,device,'beam_lm',4)
    cached={}
    if cache_run is not None:
        old=json.loads((cache_run/f'route_{route}/provenance.json').read_text(encoding='utf-8'))
        for key in ['route','device','decoder','batch_size','threads','torch_version','cuda_available','vendor_sha256']:
            require(old[key]==native[key],f'Baseline settings differ: {key}; use --no-cache and a fresh run folder for a new device/environment')
        for r in read_jsonl(cache_run/f'route_{route}/line_predictions.jsonl'):
            if r['status']=='ok':cached.setdefault((r['job']['page_id'],r['job']['image_sha256']),r)
    output=run/'recognition'/f'route_{route}';output.mkdir(parents=True,exist_ok=True)
    receipt={'native':native,'worker_sha256':sha256(Path(__file__)),'jobs_sha256':sha256(run/'jobs.jsonl'),
             'selected_pages':pages,'baseline_provenance_sha256':sha256(cache_run/f'route_{route}/provenance.json') if cache_run else None}
    if (output/'provenance.json').exists():require(json.loads((output/'provenance.json').read_text(encoding='utf-8'))==receipt,'Resume signature differs')
    json_file(output/'provenance.json',receipt);json_file(output/'status.json',{'status':'RUNNING'})
    engine=load_engine(route,VENDOR,device,'beam_lm');torch.set_num_threads(4)
    records=[];fresh=0;reused=0
    for index,job in enumerate(jobs):
        path=Path(job['image_path']);require(sha256(path)==job['image_sha256'],'Crop changed')
        target=output/'lines'/f"{job['job_id']}.json"
        if target.exists():
            record=json.loads(target.read_text(encoding='utf-8'));require(record['job']==job,'Cached job changed');reused+=1
        else:
            started=time.perf_counter();prior=cached.get((job['page_id'],job['image_sha256']))
            try:
                if prior:
                    raw=copy.deepcopy(prior['raw']);raw['line_id']=job['job_id'];reused+=1
                else:raw=engine.recognize_line(path,line_id=job['job_id']);fresh+=1
                record={'job':job,'status':'ok','text':raw['text'],'raw':to_json(raw),'elapsed_seconds':time.perf_counter()-started,
                        'baseline_cache_job_id':prior['job']['job_id'] if prior else None}
                if route=='a':
                    record['character_polygons_page']=[transform_points([[a,b],[c,b],[c,d],[a,d]],job['crop_to_page']).tolist() for a,b,c,d in raw['boxes']]
            except Exception as error:
                record={'job':job,'status':'error','text':'','error':f'{type(error).__name__}: {error}','elapsed_seconds':time.perf_counter()-started}
            json_file(target,record)
        records.append(record)
        if (index+1)%10==0 or index+1==len(jobs):
            print(route,index+1,'/',len(jobs),flush=True)
            json_file(output/'status.json',{'status':'RUNNING','completed_lines':index+1,'total_lines':len(jobs),
                                           'elapsed_seconds':time.perf_counter()-worker_started,'started_at_utc':started_at})
    outputs=[]
    for page in pages:
        ordered=sorted([r for r in records if r['job']['page_id']==page],key=lambda r:r['job']['order'])
        out={'page_id':page,'text':''.join(r['text'] for r in ordered),'line_texts':[r['text'] for r in ordered],
             'failed_lines':sum(r['status']!='ok' for r in ordered)};outputs.append(out)
        path=output/'pages'/f'{page}.txt';path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(out['line_texts'])+'\n',encoding='utf-8')
    jsonl_file(output/'line_predictions.jsonl',records);jsonl_file(output/'page_predictions.jsonl',outputs)
    json_file(output/'status.json',{'status':'PASS' if all(r['status']=='ok' for r in records) else 'COMPLETE_WITH_ERRORS',
                                   'pages':len(pages),'jobs':len(jobs),'fresh_calls_this_invocation':fresh,'reused_results_this_invocation':reused,
                                   'elapsed_seconds':time.perf_counter()-worker_started,'started_at_utc':started_at,
                                   'completed_at_utc':datetime.now(timezone.utc).isoformat(),
                                   'failed_lines':sum(r['status']!='ok' for r in records)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cache-run',type=Path,default=ROOT/'outputs/integration_dev8_v1')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--no-cache',action='store_true',help='Do not reuse baseline inference, e.g. when changing device')
    parser.add_argument('--routes',nargs='+',choices=['a','b'],default=['b']);parser.add_argument('--worker',choices=['a','b'])
    parser.add_argument('--pages',nargs='+')
    args=parser.parse_args()
    if args.worker:worker(args.run,args.worker,None if args.no_cache else args.cache_run,args.pages,args.device)
    else:
        for route in args.routes:
            cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',route,'--run',str(args.run.resolve()),'--cache-run',str(args.cache_run.resolve()),'--device',args.device]
            if args.no_cache:cmd.append('--no-cache')
            if args.pages:cmd.extend(['--pages',*args.pages])
            subprocess.run(cmd,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
