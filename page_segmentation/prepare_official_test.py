from release_data import DATA_ROOT,annotation
"""Restore test pages and isolated GT crops; never tune or recognize test data."""
import importlib.util
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from PIL import Image
from prepare_page_manifest import ROOT,read_jsonl,require,sha256
from prepare_pages import restore_page,verified_png,json_file,jsonl_file

RUN=ROOT/'outputs/b1_official_test_gpu_v1'


def main():
    require(not RUN.exists(),'Use a new official-test experiment directory')
    RUN.mkdir(parents=True)
    config=json.loads((ROOT/'configs/curved_validation_gpu_v1.json').read_text(encoding='utf-8'))
    config['evaluation'].update({'development_split':'fixed_historical_official_test_300_pages',
                                 'full_validation':False,'official_test':True,'selection_on_test':False})
    json_file(RUN/'frozen_config.json',config)
    spec=importlib.util.spec_from_file_location('official_test_dgrl',ROOT/'dgrl.py')
    reader=importlib.util.module_from_spec(spec);sys.modules[spec.name]=reader;spec.loader.exec_module(reader)
    rows=read_jsonl(ROOT/'manifests/test_pages.jsonl')
    require(len(rows)==300 and len({r['writer'] for r in rows})==60,'Official test inventory differs')
    images=[];ready=[];refs=[];jobs=[];inventory=[];page_checks=[]
    for index,row in enumerate(rows):
        require(row['split']=='test' and row['source'].startswith('HWDB2.1Test/'),'Unexpected test source')
        source=DATA_ROOT/row['source'];require(sha256(source)==row['source_sha256'],'DGRL changed')
        page=reader.read_page(source)
        gt=annotation(page,row);json_file(ROOT/'data'/row['annotation_path'],gt)
        require(gt['page_id']==row['page_id'] and len(gt['lines'])==len(page['lines']),'GT inventory differs')
        canvas,stats=restore_page(page);path=ROOT/'data'/row['image_path'];verified_png(path,canvas)
        image={k:row[k] for k in ['page_id','image_path','width','height']};image['image_sha256']=sha256(path)
        images.append(image);ready.append({**row,'image_status':'verified','image_sha256':image['image_sha256'],'image_bytes':path.stat().st_size})
        inventory.append({'page_id':row['page_id']})
        refs.append({'page_id':row['page_id'],'writer':row['writer'],'valid_for_page_cer':gt['valid_for_page_cer'],
                     'reference':''.join(l['text'] for l in gt['lines']),
                     'exclusion_reason':None if gt['valid_for_page_cer'] else 'invalid_or_empty_GT_line_transcription',
                     'lines':[{'order':l['order_gt'],'text':l['text'],'valid_for_cer':l['valid_for_text_scoring']} for l in gt['lines']]})
        for line,annotation in zip(page['lines'],gt['lines']):
            require(line.index==annotation['order_gt'],'GT line order differs')
            crop=RUN/'gt/lines'/row['page_id']/f'line_{line.index:03d}.png'
            verified_png(crop,np.asarray(line.image()))
            jobs.append({'job_id':f"{row['page_id']}--gt--{line.index:03d}",'page_id':row['page_id'],'order':line.index,
                         'image_path':str(crop.resolve()),'image_sha256':sha256(crop),
                         'crop_to_page':[[1,0,line.left],[0,1,line.top],[0,0,1]]})
        page_checks.append({'page_id':row['page_id'],'source_sha256':row['source_sha256'],
                            'image_sha256':image['image_sha256'],'composition_checks':stats})
        if (index+1) in [75,150,225,300]:print(f'Test data preparation: {(index+1)*100//300}% ({index+1}/300 pages)',flush=True)
    jsonl_file(ROOT/'data/manifests/test_images.jsonl',images)
    jsonl_file(ROOT/'data/manifests/test_pages_ready.jsonl',ready)
    jsonl_file(RUN/'gt/jobs.jsonl',jobs);json_file(RUN/'gt/page_inventory.json',inventory)
    json_file(RUN/'references_evaluation_only.json',refs)
    valid=[r for r in refs if r['valid_for_page_cer']]
    require(len(valid)==253 and len(jobs)==3524,'Frozen test page/line population differs')
    require(sum(l['valid_for_cer'] for r in refs for l in r['lines'])==3432,'Valid GT line population differs')
    json_file(RUN/'preparation.json',{'status':'PASS','completed_at_utc':datetime.now(timezone.utc).isoformat(),
                                    'pages':300,'writers':60,'gt_lines':3524,'primary_pages':253,
                                    'primary_reference_characters':sum(len(r['reference']) for r in valid),
                                    'valid_gt_lines':3432,'images_manifest_sha256':sha256(ROOT/'data/manifests/test_images.jsonl'),
                                    'source_manifest_sha256':sha256(ROOT/'manifests/test_pages.jsonl'),
                                    'gt_jobs_sha256':sha256(RUN/'gt/jobs.jsonl'),'pages_checked':page_checks})
    print('Test data preparation PASS; no recognition or parameter selection performed',flush=True)


if __name__=='__main__':main()
