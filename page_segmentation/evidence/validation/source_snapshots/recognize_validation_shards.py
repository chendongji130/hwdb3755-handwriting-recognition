"""Four disjoint page shards for the frozen validation CNN, with exact merge checks."""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
import shutil
from prepare_page_manifest import ROOT,read_jsonl,require,sha256
from prepare_pages import json_file,jsonl_file

RUN=ROOT/'outputs/curved_validation_gpu_v1'


def main():
    started=time.perf_counter();started_utc=datetime.now(timezone.utc).isoformat()
    pages=read_jsonl(RUN/'page_predictions.jsonl');jobs=read_jsonl(RUN/'jobs.jsonl')
    require(len(pages)==120 and len({j['job_id'] for j in jobs})==len(jobs),'Unexpected inventory')
    serial=(RUN/'recognition/route_a').resolve();archive=(RUN/'recognition/route_a_serial_checkpoint').resolve()
    require(serial.is_relative_to(RUN.resolve()) and archive.is_relative_to(RUN.resolve()),'Archive path escaped run')
    require(not archive.exists(),'Serial checkpoint archive already exists')
    serial.rename(archive)
    oldstatus=json.loads((archive/'status.json').read_text(encoding='utf-8'))
    checkpoints={p.stem:p for p in (archive/'lines').glob('*.json')}
    json_file(archive/'interruption.json',{'status':'INTERRUPTED_FOR_PAGE_SHARDING','old_status':oldstatus,'completed_checkpoint_files':len(checkpoints)})
    jobmap={p['page_id']:[j for j in jobs if j['page_id']==p['page_id']] for p in pages}
    buckets=[[] for _ in range(4)];loads=[0]*4
    for p in sorted(pages,key=lambda p:(-len(jobmap[p['page_id']]),p['page_id'])):
        i=min(range(4),key=lambda i:loads[i]);buckets[i].append(p);loads[i]+=len(jobmap[p['page_id']])
    paths=[];logs=[];processes=[]
    for i,bucket in enumerate(buckets):
        bucket.sort(key=lambda p:p['page_id']);dest=RUN/'cnn_shards'/f'{i:02d}';dest.mkdir(parents=True,exist_ok=False)
        selected={p['page_id'] for p in bucket};localjobs=[j for j in jobs if j['page_id'] in selected]
        jsonl_file(dest/'jobs.jsonl',localjobs);jsonl_file(dest/'page_predictions.jsonl',bucket)
        shutil.copyfile(RUN/'config.json',dest/'config.json')
        linefolder=dest/'recognition/route_a/lines';linefolder.mkdir(parents=True)
        for job in localjobs:
            previous=checkpoints.get(job['job_id'])
            if previous:
                record=json.loads(previous.read_text(encoding='utf-8'))
                require(record['job']==job and record['status']=='ok','Checkpoint identity/status differs')
                shutil.copyfile(previous,linefolder/previous.name)
        paths.append(dest)
    execution={'scope':'Same frozen crops/model/decoder; disjoint whole-page CNN shards only; 4 CPU threads per worker',
               'started_at_utc':started_utc,'serial_completed_checkpoints':len(checkpoints),
               'serial_provenance_sha256':sha256(archive/'provenance.json'),'loads':loads,
               'launcher_sha256':sha256(Path(__file__)),'worker_sha256':sha256(ROOT/'recognize_optimization.py')}
    json_file(RUN/'cnn_sharding_execution.json',execution)
    try:
        for dest in paths:
            log=(dest/'worker.log').open('w',encoding='utf-8');logs.append(log)
            cmd=[sys.executable,str(ROOT/'recognize_optimization.py'),'--worker','a','--run',str(dest),'--device','cuda','--no-cache']
            processes.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
        while any(p.poll() is None for p in processes):time.sleep(.5)
        require(all(p.returncode==0 for p in processes),'CNN shard failed; inspect cnn_shards/*/worker.log')
        allrecords=[];allpages=[];receipts=[];statuses=[]
        for dest in paths:
            folder=dest/'recognition/route_a';status=json.loads((folder/'status.json').read_text(encoding='utf-8'))
            require(status['status']=='PASS','CNN shard has failed lines')
            statuses.append(status);prov=json.loads((folder/'provenance.json').read_text(encoding='utf-8'))
            if receipts:require(prov['native']==receipts[0]['provenance']['native'],'Shard recognizer settings differ')
            receipts.append({'path':str(dest.relative_to(RUN)),'provenance':prov,'provenance_sha256':sha256(folder/'provenance.json'),
                             'line_results_sha256':sha256(folder/'line_predictions.jsonl')})
            allrecords.extend(read_jsonl(folder/'line_predictions.jsonl'));allpages.extend(read_jsonl(folder/'page_predictions.jsonl'))
        require(len(allrecords)==len(jobs) and {r['job']['job_id'] for r in allrecords}=={j['job_id'] for j in jobs},'Missing/duplicate merged line')
        expected={j['job_id']:j for j in jobs}
        require(all(r['job']==expected[r['job']['job_id']] for r in allrecords),'Merged job differs')
        require(len(allpages)==120 and {p['page_id'] for p in allpages}=={p['page_id'] for p in pages},'Missing/duplicate merged page')
        folder=RUN/'recognition/route_a';folder.mkdir(exist_ok=False)
        allrecords.sort(key=lambda r:(r['job']['page_id'],r['job']['order']));allpages.sort(key=lambda p:p['page_id'])
        jsonl_file(folder/'line_predictions.jsonl',allrecords);jsonl_file(folder/'page_predictions.jsonl',allpages)
        for page in allpages:
            p=folder/'pages'/f"{page['page_id']}.txt";p.parent.mkdir(exist_ok=True);p.write_text('\n'.join(page['line_texts'])+'\n',encoding='utf-8')
        json_file(folder/'provenance.json',{'native':receipts[0]['provenance']['native'],'shards':receipts,'execution':execution,
                                          'jobs_sha256':sha256(RUN/'jobs.jsonl')})
        json_file(folder/'status.json',{'status':'PASS','pages':120,'jobs':len(jobs),'failed_lines':0,'shards':4,
                                       'fresh_calls_this_invocation':sum(s['fresh_calls_this_invocation'] for s in statuses),
                                       'reused_serial_checkpoints':sum(s['reused_results_this_invocation'] for s in statuses),
                                       'shard_wall_seconds':time.perf_counter()-started,
                                       'started_at_utc':started_utc,'completed_at_utc':datetime.now(timezone.utc).isoformat()})
        print('CNN shards merged:',len(allrecords),'lines;',len(allpages),'pages',flush=True)
    finally:
        for process in processes:
            if process.poll() is None:process.terminate()
        for log in logs:log.close()


if __name__=='__main__':main()
