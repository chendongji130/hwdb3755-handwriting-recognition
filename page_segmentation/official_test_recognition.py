"""Frozen GT/B1 test inference; group progress is emitted only at quartiles."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
from prepare_page_manifest import ROOT,read_jsonl,require,sha256
from prepare_pages import json_file as write_json_once,jsonl_file
from recognize_pages import load_engine,provenance,to_json,VENDOR
from page_optimization import transform_points

RUN=ROOT/'outputs/b1_official_test_gpu_v1'


def json_file(path,value):
    # A Windows reader may briefly prevent atomic replacement of status.json.
    for attempt in range(20):
        try:
            write_json_once(path,value);return
        except PermissionError:
            if attempt==19:raise
            time.sleep(min(.5,.025*(attempt+1)))


def worker(folder,route):
    import torch
    started=time.perf_counter()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    require(torch.cuda.is_available(),'CUDA unavailable')
    jobs=read_jsonl(folder/'jobs.jsonl')
    inventory=json.loads((folder/'page_inventory.json').read_text(encoding='utf-8'))
    require(all(set(j)=={'job_id','page_id','order','image_path','image_sha256','crop_to_page'} for j in jobs),'Unexpected job fields; references forbidden')
    require(all(set(p)=={'page_id'} for p in inventory),'Inference inventory must contain page IDs only')
    require(len({j['job_id'] for j in jobs})==len(jobs),'Duplicate jobs')
    for p in inventory:
        orders=sorted(j['order'] for j in jobs if j['page_id']==p['page_id'])
        require(orders==list(range(len(orders))),'Missing or duplicate line order')
    native=provenance(route,VENDOR,'cuda','beam_lm',4)
    receipt={'native':native,'worker_sha256':sha256(Path(__file__)),'jobs_sha256':sha256(folder/'jobs.jsonl'),
             'inventory_sha256':sha256(folder/'page_inventory.json')}
    if (folder/'provenance.json').exists():
        previous=json.loads((folder/'provenance.json').read_text(encoding='utf-8'))
        if previous!=receipt:
            revision=json.loads((RUN/'execution_revision_01.json').read_text(encoding='utf-8'))
            require(previous['worker_sha256']==revision['previous_worker_sha256'],'Unknown predecessor worker')
            comparable={**previous,'worker_sha256':receipt['worker_sha256']}
            require(comparable==receipt,'Resume changed native model, inputs or settings')
            json_file(folder/'provenance_before_execution_revision_01.json',previous)
    json_file(folder/'provenance.json',receipt)
    json_file(folder/'status.json',{'status':'LOADING','completed_lines':0,'total_lines':len(jobs)})
    engine=load_engine(route,VENDOR,'cuda','beam_lm');torch.set_num_threads(4)
    records=[];fresh=0;reused=0
    for index,job in enumerate(jobs):
        path=Path(job['image_path']);require(sha256(path)==job['image_sha256'],'Changed crop')
        target=folder/'lines'/f"{job['job_id']}.json"
        if target.exists():
            record=json.loads(target.read_text(encoding='utf-8'));require(record['job']==job,'Cached job changed');reused+=1
        else:
            t=time.perf_counter()
            try:
                raw=engine.recognize_line(path,line_id=job['job_id']);fresh+=1
                require(isinstance(raw['text'],str),'Invalid model output')
                record={'job':job,'status':'ok','text':raw['text'],'raw':to_json(raw),'elapsed_seconds':time.perf_counter()-t}
                if route=='a':
                    record['character_polygons_page']=[transform_points([[a,b],[c,b],[c,d],[a,d]],job['crop_to_page']).tolist() for a,b,c,d in raw['boxes']]
            except Exception as error:
                record={'job':job,'status':'error','text':'','error':f'{type(error).__name__}: {error}',
                        'elapsed_seconds':time.perf_counter()-t}
            json_file(target,record)
        records.append(record)
        if (index+1)%10==0 or index+1==len(jobs):
            json_file(folder/'status.json',{'status':'RUNNING','completed_lines':index+1,'total_lines':len(jobs),
                                           'elapsed_seconds':time.perf_counter()-started,
                                           'failed_lines':sum(r['status']!='ok' for r in records)})
    jsonl_file(folder/'line_predictions.jsonl',records)
    failed=sum(r['status']!='ok' for r in records)
    json_file(folder/'status.json',{'status':'PASS' if not failed else 'COMPLETE_WITH_ERRORS',
                                   'completed_lines':len(records),'total_lines':len(jobs),'failed_lines':failed,
                                   'fresh_calls':fresh,'reused_results':reused,'elapsed_seconds':time.perf_counter()-started,
                                   'completed_at_utc':datetime.now(timezone.utc).isoformat()})


def create_shards(kind,route,count,resume=False):
    group=RUN/'groups'/f'{kind}_{route}'
    source=RUN/kind
    jobs=read_jsonl(source/'jobs.jsonl')
    pages=([p['page_id'] for p in read_jsonl(source/'page_predictions.jsonl')] if kind=='b1' else
           [p['page_id'] for p in json.loads((source/'page_inventory.json').read_text(encoding='utf-8'))])
    require(len(pages)==300 and len(set(pages))==300,'Test page inventory differs')
    if group.exists():
        require(resume,'Group exists; explicit --resume required')
        setup=json.loads((group/'setup.json').read_text(encoding='utf-8'))
        require(setup['source_jobs_sha256']==sha256(source/'jobs.jsonl') and setup['shards']==count and setup['route']==route and setup['input_kind']==kind,'Resume group settings differ')
        shards=sorted((group/'shards').iterdir())
        require(len(shards)==count and all(p.is_dir() for p in shards),'Shard inventory differs')
        local=[j for p in shards for j in read_jsonl(p/'jobs.jsonl')]
        require(len(local)==len(jobs) and sorted(local,key=lambda j:j['job_id'])==sorted(jobs,key=lambda j:j['job_id']),'Resume jobs differ')
        return group,shards,jobs,pages
    group.mkdir(parents=True,exist_ok=False)
    jobmap={page:[j for j in jobs if j['page_id']==page] for page in pages}
    buckets=[[] for _ in range(count)];loads=[0]*count
    for page in sorted(pages,key=lambda p:(-len(jobmap[p]),p)):
        i=min(range(count),key=lambda i:loads[i]);buckets[i].append(page);loads[i]+=len(jobmap[page])
    shards=[]
    for i,bucket in enumerate(buckets):
        folder=group/'shards'/f'{i:02d}';folder.mkdir(parents=True)
        selected=set(bucket);local=[j for j in jobs if j['page_id'] in selected]
        jsonl_file(folder/'jobs.jsonl',local);json_file(folder/'page_inventory.json',[{'page_id':p} for p in sorted(bucket)])
        shards.append(folder)
    json_file(group/'setup.json',{'input_kind':kind,'route':route,'pages':300,'jobs':len(jobs),'shards':count,
                                 'loads':loads,'source_jobs_sha256':sha256(source/'jobs.jsonl')})
    return group,shards,jobs,pages


def merge(group,shards,expected_jobs,pages):
    records=[];receipts=[];statuses=[]
    for folder in shards:
        status=json.loads((folder/'status.json').read_text(encoding='utf-8'))
        require(status['status'] in ['PASS','COMPLETE_WITH_ERRORS'],'Shard incomplete')
        statuses.append(status)
        prov=json.loads((folder/'provenance.json').read_text(encoding='utf-8'))
        if receipts:require(prov['native']==receipts[0]['provenance']['native'],'Shard model/settings differ')
        receipts.append({'folder':str(folder.relative_to(RUN)),'provenance':prov,
                         'provenance_sha256':sha256(folder/'provenance.json'),'line_results_sha256':sha256(folder/'line_predictions.jsonl')})
        records.extend(read_jsonl(folder/'line_predictions.jsonl'))
    require(len(records)==len(expected_jobs) and len({r['job']['job_id'] for r in records})==len(records),'Missing or duplicate results')
    expected={j['job_id']:j for j in expected_jobs}
    require({r['job']['job_id'] for r in records}==set(expected),'Result IDs differ')
    require(all(r['job']==expected[r['job']['job_id']] for r in records),'Result job changed')
    records.sort(key=lambda r:(r['job']['page_id'],r['job']['order']))
    jsonl_file(group/'line_predictions.jsonl',records)
    outputs=[]
    for page in sorted(pages):
        lines=[r for r in records if r['job']['page_id']==page]
        outputs.append({'page_id':page,'text':''.join(r['text'] for r in lines),
                        'line_texts':[r['text'] for r in lines],'failed_lines':sum(r['status']!='ok' for r in lines)})
        target=group/'pages'/f'{page}.txt';target.parent.mkdir(exist_ok=True)
        target.write_text('\n'.join(r['text'] for r in lines)+'\n',encoding='utf-8')
    jsonl_file(group/'page_predictions.jsonl',outputs)
    json_file(group/'provenance.json',{'native':receipts[0]['provenance']['native'],'shards':receipts})
    failed=sum(r['status']!='ok' for r in records)
    json_file(group/'status.json',{'status':'PASS' if not failed else 'COMPLETE_WITH_ERRORS','pages':300,'jobs':len(records),
                                  'failed_lines':failed,'fresh_calls':sum(s['fresh_calls'] for s in statuses),
                                  'reused_results':sum(s['reused_results'] for s in statuses)})


def launch(resume=False):
    started=time.perf_counter();specs=[];children=[];logs=[];milestones={}
    require(resume or not (RUN/'groups').exists(),'Group outputs already exist')
    for kind in ['b1','gt']:
        for route in ['a','b']:specs.append((kind,route,*create_shards(kind,route,3 if route=='a' else 1,resume)))
    files=['official_test_recognition.py','prepare_official_test.py','segment_official_test.py','evaluate_official_test.py','page_optimization.py','run_page_optimization.py',
           'recognize_pages.py','prepare_pages.py','evaluate_optimization.py']
    snapshot=RUN/'source_snapshots';snapshot.mkdir(exist_ok=True)
    import shutil
    if not resume:
        for name in files:shutil.copyfile(ROOT/name,snapshot/name)
    val=json.loads((ROOT/'reports/curved_validation_gpu_v1_protocol.json').read_text(encoding='utf-8'))
    require(sha256(ROOT/'page_optimization.py')==val['sha256']['page_optimization.py'],'Validated detector changed')
    config=json.loads((RUN/'frozen_config.json').read_text(encoding='utf-8'))
    previous=json.loads((ROOT/'configs/curved_validation_gpu_v1.json').read_text(encoding='utf-8'))
    require(all(config[k]==previous[k] for k in ['deskew','split','paths','assignment','recognition']),'Frozen parameters differ')
    protocol={'scope':'Previously viewed official historical test, no test selection; GT/B1 only, no B0',
              'created_at_utc':datetime.now(timezone.utc).isoformat(),'variant':'curved','pages':300,'primary_pages':253,
              'device':'cuda','batch_size':1,'threads_per_worker':4,'cnn_workers_per_group':3,
              'jobs_per_group':{group.name:len(jobs) for kind,route,group,shards,jobs,pages in specs},
              'config_sha256':sha256(RUN/'frozen_config.json'),
              'source_sha256':{name:sha256(ROOT/name) for name in files},
              'preparation_sha256':sha256(RUN/'preparation.json'),
              'reference_sha256':sha256(RUN/'references_evaluation_only.json'),
              'test_image_manifest_sha256':sha256(ROOT/'data/manifests/test_images.jsonl'),
              'native':{route:provenance(route,VENDOR,'cuda','beam_lm',4) for route in ['a','b']}}
    if resume:
        original=json.loads((RUN/'protocol.json').read_text(encoding='utf-8'))
        effective=json.loads((RUN/'effective_protocol.json').read_text(encoding='utf-8'))
        for key in ['native','jobs_per_group','config_sha256','reference_sha256','preparation_sha256','test_image_manifest_sha256']:
            require(protocol[key]==original[key],f'Resume changed frozen input/model/config: {key}')
        require(protocol['source_sha256']==effective['source_sha256'],'Resume source differs from declared execution revision')
        protocol=effective
    else:json_file(RUN/'protocol.json',protocol)
    json_file(RUN/'status.json',{'status':'RUNNING','started_at_utc':protocol['created_at_utc'],'resumed':resume})
    try:
        for kind,route,group,shards,jobs,pages in specs:
            completed=sum(len(list((p/'lines').glob('*.json'))) for p in shards) if resume else 0
            milestones[group.name]=min(4,4*completed//max(1,len(jobs)))
            for folder in shards:
                log=(folder/'worker.log').open('w',encoding='utf-8');logs.append(log)
                cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',route,'--folder',str(folder)]
                process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                children.append((process,folder,group))
        merged=set()
        while True:
            for process,folder,group in children:
                require(process.poll() in [None,0],f'Worker crashed: {folder}; inspect worker.log')
            for kind,route,group,shards,jobs,pages in specs:
                done=0;terminal=True
                for folder in shards:
                    status_path=folder/'status.json'
                    status=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
                    done+=status.get('completed_lines',0)
                    terminal &= status.get('status') in ['PASS','COMPLETE_WITH_ERRORS']
                quarter=min(4,4*done//max(1,len(jobs)))
                while milestones[group.name]<quarter:
                    milestones[group.name]+=1
                    label=('B1' if kind=='b1' else 'GT')+' -> '+('CNN' if route=='a' else 'CRNN')
                    print(f'{label}: {milestones[group.name]*25}% ({done}/{len(jobs)} lines)',flush=True)
                if terminal and all(p.poll()==0 for p,f,g in children if g==group) and group.name not in merged:
                    merge(group,shards,jobs,pages);merged.add(group.name)
            if len(merged)==4:break
            time.sleep(2)
        statuses={group.name:json.loads((group/'status.json').read_text(encoding='utf-8')) for kind,route,group,shards,jobs,pages in specs}
        wall=(datetime.now(timezone.utc)-datetime.fromisoformat(protocol['created_at_utc'])).total_seconds()
        json_file(RUN/'status.json',{'status':'PASS' if all(s['status']=='PASS' for s in statuses.values()) else 'COMPLETE_WITH_ERRORS',
                                    'groups':statuses,'elapsed_seconds':wall,'active_controller_seconds_this_attempt':time.perf_counter()-started,
                                    'completed_at_utc':datetime.now(timezone.utc).isoformat()})
    finally:
        for process,folder,group in children:
            if process.poll() is None:process.terminate()
        for log in logs:log.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',choices=['a','b']);parser.add_argument('--folder',type=Path)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.worker:worker(args.folder,args.worker)
    else:launch(args.resume)
