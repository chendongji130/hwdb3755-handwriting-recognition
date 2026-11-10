from release_data import font
"""GT-free, small-manifest page segmentation experiments with full coordinate maps."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image,ImageDraw,ImageFont
import numpy as np

from page_optimization import optimize_page
from prepare_page_manifest import ROOT,read_jsonl,sha256,require,canonical_source
from prepare_pages import json_file,jsonl_file


def run(manifest,output,variant,config_path):
    rows=read_jsonl(manifest);require(rows,'Empty manifest')
    require(not output.exists() or not any(output.iterdir()),'Use a new/empty output folder')
    require(len({r['page_id'] for r in rows})==len(rows),'Duplicate page ID')
    require(all(set(r)<={'page_id','image_path','image_sha256','width','height'} for r in rows),'GT-free image manifest required')
    config=json.loads(config_path.read_text(encoding='utf-8'));output.mkdir(parents=True,exist_ok=True)
    (output/'detector_snapshot.py').write_bytes((ROOT/'page_optimization.py').read_bytes())
    json_file(output/'run.json',{'status':'RUNNING','variant':variant})
    json_file(output/'config.json',config)
    pages=[];jobs=[]
    for row in rows:
        source=(ROOT/'data'/canonical_source(row['image_path'])).resolve()
        require(source.is_relative_to((ROOT/'data').resolve()) and sha256(source)==row['image_sha256'],'Input source differs')
        started=time.perf_counter();result=optimize_page(source,variant,config);elapsed=time.perf_counter()-started
        working=output/'working_pages'/f"{row['page_id']}.png";working.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(result['working']).save(working)
        lines=[]
        for line in result['lines']:
            job_id=f"{row['page_id']}--{variant}--{line.order:03d}"
            path=output/'lines'/row['page_id']/f'line_{line.order:03d}.png';path.parent.mkdir(parents=True,exist_ok=True);line.image.save(path)
            mask_path=None
            if line.mask is not None:
                mask_path=path.with_name(path.stem+'_mask.png');Image.fromarray(line.mask.astype(np.uint8)*255).save(mask_path)
            item={'job_id':job_id,'order':line.order,'bbox_xyxy':line.bbox,'polygon':line.polygon,
                  'working_bbox':line.working_bbox,'crop_to_page':line.crop_to_page,
                  'image_path':str(path.resolve()),'image_sha256':sha256(path),
                  'mask_path':str(mask_path.resolve()) if mask_path else None}
            lines.append(item)
            jobs.append({k:item[k] for k in ['job_id','order','image_path','image_sha256','crop_to_page']} | {'page_id':row['page_id']})
        page={'page_id':row['page_id'],'source_image_path':row['image_path'],'source_image_sha256':row['image_sha256'],
              'status':result['status'],'variant':variant,'lines':lines,'work_to_page':result['work_to_page'].tolist(),
              'working_image':str(working.resolve()),'elapsed_seconds':elapsed,'diagnostics':result['diagnostics']}
        pages.append(page)
        with Image.open(source) as im:preview=im.convert('RGB')
        draw=ImageDraw.Draw(preview)
        for line in lines:
            polygon=[tuple(p) for p in line['polygon']];draw.line(polygon+[polygon[0]],fill=(0,150,40),width=4)
            draw.text(tuple(line['polygon'][0]),str(line['order']+1),fill=(20,20,200),font=font(30))
        preview.thumbnail((850,1150));out=Image.new('RGB',(preview.width,preview.height+40),'white');out.paste(preview,(0,40))
        ImageDraw.Draw(out).text((8,8),f"{variant} | {row['page_id'].split('--')[1]}",fill='black',font=font(20))
        p=output/'previews'/f"{row['page_id']}.png";p.parent.mkdir(parents=True,exist_ok=True);out.save(p)
        print(row['page_id'].split('--')[1],variant,'angle',round(result['diagnostics']['applied_correction_degrees'],2),'lines',len(lines),flush=True)
    jsonl_file(output/'page_predictions.jsonl',pages);jsonl_file(output/'jobs.jsonl',jobs)
    json_file(output/'run.json',{'status':'PASS','variant':variant,'pages':len(pages),'line_jobs':len(jobs),
                               'manifest_sha256':sha256(manifest),'source_sha256':sha256(ROOT/'page_optimization.py'),
                               'config_sha256':sha256(config_path),'config':config,
                               'scope':'Full validation; official test excluded' if config.get('evaluation',{}).get('full_validation') else 'Small development/check manifests only'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/manifests/train_development_images.jsonl')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--variant',required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/optimization_v1.json')
    args=parser.parse_args();run(args.manifest,args.output,args.variant,args.config)
