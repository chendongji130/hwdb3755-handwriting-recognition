"""Frozen regression on prior datasets; retain every prediction and image crop."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch,numpy as np,shutil,unicodedata,datetime
from common import *
from pipeline import scored,page_features,predictions,aggregate
from metrics import edit_counts
METHODS=['selected','local','v4','legacy','greedy']
def compare(ref,preds,**metadata):return metadata|{'reference':ref}|preds|{k+'_edits':edit_counts(ref,s) for k,s in preds.items()}
def clean(s):return ''.join(s.split())
def normalize(s):return ''.join(c for c in unicodedata.normalize('NFKC',clean(s)) if not unicodedata.category(c).startswith('P'))
def main():
 # A separate process may precompute completed domains while images are generated.
 import time
 while (ROOT/'cache/precompute.running').exists():time.sleep(5)
 verify_frozen();cfg=read(ROOT/'config.json')['decoder'];metrics={};allpred={};oracle={}
 for domain in ['test','synthetic','pages','personal']:
  data=scored(domain);features=page_features(domain,data,cfg['local']);pred=predictions(data,features,cfg['local'],cfg['cross']);jsonl(ROOT/'results'/f'{domain}_line_predictions.jsonl',pred);allpred[domain]=pred
  if domain in ['test','synthetic']:
   evaluated=[compare(r['reference'],{m:r[m] for m in METHODS},id=r['id'],writer=r['writer']) for r in pred]
   jsonl(ROOT/'results'/f'{domain}_evaluation.jsonl',evaluated);metrics[domain]={m:aggregate(evaluated,m+'_edits') for m in METHODS}
  print('Decoded '+domain,flush=True)
 write(ROOT/'results/personal_prediction_completed.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'prediction_sha256':sha(ROOT/'results/personal_line_predictions.jsonl'),'parameter_sha256':sha(ROOT/'results/frozen.json'),'this_evaluation_opens_personal_references_after_predictions':True,'previously_seen_regression_samples':True})
 for domain in ['pages','personal']:
  groups={}
  for r in allpred[domain]:groups.setdefault(r['page'],[]).append(r)
  refs={r['id']:r['reference'] for r in rows(V2/'results/test_predictions.jsonl')} if domain=='pages' else {p:clean((PERSONAL/(p+'.txt')).read_text(encoding='utf-8')) for p in ['page1','page2']}
  evaluated=[]
  for page,ls in groups.items():
   ls.sort(key=lambda r:r['line_index']);preds={m:''.join(r[m] for r in ls) for m in METHODS};row=compare(refs[page],preds,id=page,line_count=len(ls));evaluated.append(row)
   out=ROOT/('outputs' if domain=='pages' else 'personal')/page;out.mkdir(parents=True,exist_ok=True);source=PREVIOUS_V4/('outputs' if domain=='pages' else 'personal')/page
   for p in source.glob('*.png'):shutil.copy2(p,out/p.name)
   if domain=='personal':shutil.copy2(source/'original.jpg',out/'original.jpg');row['without_punctuation']={m:edit_counts(normalize(refs[page]),normalize(row[m])) for m in METHODS}
   for m in METHODS:(out/(m+'.txt')).write_text('\n'.join(r[m] for r in ls),encoding='utf-8')
   (out/'reference.txt').write_text(refs[page],encoding='utf-8');write(out/'evaluation.json',row)
  jsonl(ROOT/'results'/f'{domain}_evaluation.jsonl',evaluated);metrics[domain]={m:aggregate(evaluated,m+'_edits') for m in METHODS}
  metrics[domain]['changes_vs_v4']={'improved':sum(r['selected_edits']['distance']<r['v4_edits']['distance'] for r in evaluated),'worsened':sum(r['selected_edits']['distance']>r['v4_edits']['distance'] for r in evaluated),'same':sum(r['selected_edits']['distance']==r['v4_edits']['distance'] for r in evaluated)}
  if domain=='personal':metrics[domain]['without_punctuation']={m:aggregate([{'edits':r['without_punctuation'][m]} for r in evaluated]) for m in METHODS}
 write(ROOT/'results/regression_metrics.json',metrics)
 # Answer-aware oracle analysis occurs only after final predictions are saved.
 data=rows(ROOT/'cache/personal_scored.jsonl');refs={page:[clean(t) for t in (PERSONAL/(page+'.txt')).read_text(encoding='utf-8').splitlines() if t.strip()] for page in ['page1','page2']}
 diagnosis=[]
 for r in data:
  ref=refs[r['page']][r['line_index']];best=min(edit_counts(ref,c['text'])['distance'] for c in r['candidates']);old=min(edit_counts(ref,c['text'])['distance'] for c in r['candidates'] if c['original'])
  diagnosis.append({'id':r['id'],'reference':ref,'v4_candidate_floor':old,'v5_candidate_floor':best,'v5_candidates':len(r['candidates'])})
 write(ROOT/'results/personal_candidate_diagnosis.json',{'lines':diagnosis,'v4_floor':sum(r['v4_candidate_floor'] for r in diagnosis),'v5_floor':sum(r['v5_candidate_floor'] for r in diagnosis),'diagnostic_only_not_achievable_accuracy':True})
 print(json.dumps({d:{m:round(metrics[d][m]['cer']*100,4) for m in METHODS} for d in metrics}),flush=True)
if __name__=='__main__':main()
