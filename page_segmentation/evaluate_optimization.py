from release_data import DATA_ROOT
"""Post-hoc original-page box and foreground-region evaluation for rotated/masked crops."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from page_optimization import transform_points
from prepare_page_manifest import ROOT,read_jsonl,require,sha256
from prepare_pages import json_file
from evaluate_segmentation import match_boxes


def evaluate(run,gt_manifest):
    rows={r['page_id']:r for r in read_jsonl(gt_manifest)}
    predictions=read_jsonl(run/'page_predictions.jsonl')
    require(len(predictions)==len(rows) and {p['page_id'] for p in predictions}==set(rows),'Prediction and GT page inventory differ')
    spec=importlib.util.spec_from_file_location('optimization_gt_reader',ROOT/'dgrl.py')
    reader=importlib.util.module_from_spec(spec);sys.modules[spec.name]=reader;spec.loader.exec_module(reader)
    pages=[];refs=[]
    for pred in predictions:
        row=rows[pred['page_id']];gt=json.loads((ROOT/'data'/row['annotation_path']).read_text(encoding='utf-8'))
        source=DATA_ROOT/row['source'];require(sha256(source)==row['source_sha256'],'Changed DGRL')
        page=reader.read_page(source)
        points=[];owners=[];totals=[]
        for line in page['lines']:
            y,x=np.nonzero(np.asarray(line.image())<255)
            points.append(np.c_[x+line.left+.5,y+line.top+.5]);owners.append(np.full(len(x),line.index,dtype=np.int32));totals.append(len(x))
        original=np.concatenate(points);labels=np.concatenate(owners)
        working=transform_points(original,np.linalg.inv(np.asarray(pred['work_to_page'])))
        wx,wy=np.floor(working[:,0]).astype(int),np.floor(working[:,1]).astype(int)
        coverage=np.zeros((len(page['lines']),len(pred['lines'])),dtype=np.int64)
        for p,line in enumerate(pred['lines']):
            x0,y0,x1,y1=line['working_bbox'];inside=(wx>=x0)&(wx<x1)&(wy>=y0)&(wy<y1)
            if line['mask_path']:
                with Image.open(line['mask_path']) as image:mask=np.asarray(image)>0
                selected=np.flatnonzero(inside);inside[selected]&=mask[wy[selected]-y0,wx[selected]-x0]
            coverage[:,p]=np.bincount(labels[inside],minlength=len(page['lines']))
        matches,_,_=match_boxes([l['bbox_xyxy'] for l in gt['lines']],[l['bbox_xyxy'] for l in pred['lines']])
        kept=sum(int(coverage[g,p]) for g,p,_ in matches)
        details=[]
        for g,p,iou in matches:
            details.append({'gt':g,'pred':p,'iou':iou,'gt_foreground_region_recall':int(coverage[g,p])/max(1,totals[g]),
                            'pred_foreground_region_precision':int(coverage[g,p])/max(1,int(coverage[:,p].sum()))})
        record={'page_id':pred['page_id'],'gt_lines':len(page['lines']),'pred_lines':len(pred['lines']),
                'tp':len(matches),'fp':len(pred['lines'])-len(matches),'fn':len(page['lines'])-len(matches),
                'retained_matching_foreground':kept,'gt_foreground':sum(totals),'pred_region_foreground':int(coverage.sum()),
                'matched_pairs':details,'valid_for_page_cer':gt['valid_for_page_cer']}
        pages.append(record)
        refs.append({'page_id':pred['page_id'],'valid_for_page_cer':gt['valid_for_page_cer'],
                     'reference':''.join(l['text'] for l in gt['lines']),
                     'exclusion_reason':None if gt['valid_for_page_cer'] else 'invalid_or_empty_GT_line_transcription'})
    total={key:sum(p[key] for p in pages) for key in ['gt_lines','pred_lines','tp','fp','fn','retained_matching_foreground','gt_foreground','pred_region_foreground']}
    summary={'scope':'Post-hoc source-space box envelopes and GT ink point coverage; not direct photometric fidelity',
             'f1':2*total['tp']/max(1,2*total['tp']+total['fp']+total['fn']),**total,
             'foreground_region_recall':total['retained_matching_foreground']/max(1,total['gt_foreground']),
             'foreground_region_precision':total['retained_matching_foreground']/max(1,total['pred_region_foreground']),
             'pages':pages}
    json_file(run/'evaluation/geometry.json',summary);json_file(run/'evaluation/references.json',refs)
    print(json.dumps({k:v for k,v in summary.items() if k!='pages'},indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--gt-manifest',type=Path,default=ROOT/'data/manifests/train_development_pages_ready.jsonl')
    args=parser.parse_args();evaluate(args.run,args.gt_manifest)
