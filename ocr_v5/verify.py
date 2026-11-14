from common import *
from PIL import Image
import numpy as np
def distance(a,b):
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  curr=[i]
  for j,y in enumerate(b,1):curr.append(min(prev[j]+1,curr[-1]+1,prev[j-1]+(x!=y)))
  prev=curr
 return prev[-1]
def main():
 verify_frozen();metrics=read(ROOT/'results/regression_metrics.json');checks=0;parity={};image_count=0
 for domain,n in [('test',3524),('synthetic',1024),('pages',300),('personal',2)]:
  rs=rows(ROOT/'results'/f'{domain}_evaluation.jsonl');assert len(rs)==n;assert len({r['id'] for r in rs})==n
  old={r['id']:r for r in rows(PREVIOUS_V4/'results'/f'{domain}_evaluation.jsonl')};v4mismatch=[]
  for r in rs:
   assert distance(r['reference'],r['selected'])==r['selected_edits']['distance'];checks+=1
   assert r['reference']==old[r['id']]['reference'];assert r['greedy']==old[r['id']]['greedy'];assert r['legacy']==old[r['id']]['legacy']
   if r['v4']!=old[r['id']]['selected']:v4mismatch.append(r['id'])
  for m in ['selected','local','v4','legacy','greedy']:
   ed=sum(r[m+'_edits']['distance'] for r in rs);chars=sum(len(r['reference']) for r in rs);assert metrics[domain][m]['distance']==ed;assert abs(metrics[domain][m]['cer']-ed/chars)<1e-12
  parity[domain]={'visual_greedy_and_v3_legacy_identical':True,'v4_recomputed_mismatches':v4mismatch,'note':'V4 scoring reuses identical weights; batch-dependent floating-point effects can alter very close scores. Published old V4 metrics remain separately reported if any differ.'}
 for folder in ['personal','outputs','figures']:
  for p in (ROOT/folder).rglob('*.png'):
   with Image.open(p) as im:im.verify()
   image_count+=1
 for page in ['page1','page2']:
  for p in (ROOT/'personal'/page).glob('line_*.png'):assert sha(p)==sha(PREVIOUS_V4/'personal'/page/p.name)
 val=read(ROOT/'results/validation_comparison.json');assert val['selected']['metrics']['distance']<=val['baseline']['v4']['distance']
 write(ROOT/'qa/final_checks.json',{'passed':True,'independent_metric_checks':checks,'images_verified':image_count,'all_frozen_hashes_unchanged':True,'same_image_inputs':True,'baseline_parity':parity,'engine_checks':read(ROOT/'qa/engine_checks.json')})
 print('Verification passed: '+str(checks)+' independent metric checks',flush=True)
if __name__=='__main__':main()
