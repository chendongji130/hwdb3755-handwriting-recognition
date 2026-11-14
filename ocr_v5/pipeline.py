"""Validation-only local and cross-line selection, then frozen regression helpers."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch,numpy as np,time,datetime
from common import *
from engine import *
from metrics import edit_counts
def aggregate(rs,key='edits'):
 keys=['substitutions','deletions','insertions','distance','reference_chars'];s={k:sum(r[key][k] for r in rs) for k in keys}
 return s|{'cer':s['distance']/s['reference_chars'],'samples':len(rs),'exact':sum(r[key]['distance']==0 for r in rs)}
def scored(domain):
 out=ROOT/'cache'/f'{domain}_scored.jsonl'
 if out.exists():return rows(out)
 data=rows(ROOT/'cache'/f'{domain}_candidates.jsonl');torch.set_num_threads(4);scorer=ContextScorer('cuda');cs=[c for r in data for c in r['candidates']]
 ordered=sorted(range(len(cs)),key=lambda j:len(cs[j]['text']));start=time.monotonic()
 for offset in range(0,len(ordered),1024):
  ids=ordered[offset:offset+1024];values=scorer.score([cs[i]['text'] for i in ids],128)
  for i,s in zip(ids,values):cs[i]['neural_lm']=s
  if offset%20480==0:print(f'Neural {domain} {offset}/{len(cs)}',flush=True)
 for r in data:
  v4=max([c for c in r['candidates'] if c['original']],key=lambda c:score(c,{'optical':'base','change_penalty':0}))
  r['v4']=v4['text']
  for c in r['candidates']:c['v4_edit_distance']=edit_counts(r['v4'],c['text'])['distance']
 jsonl(out,data);write(ROOT/'results'/f'{domain}_scoring.json',{'samples':len(data),'candidates':len(cs),'seconds':time.monotonic()-start});return data
def page_features(domain,data,local):
 dest=ROOT/'cache'/f'{domain}_pages.jsonl'
 if dest.exists():return rows(dest)
 groups={}
 for r in data:groups.setdefault(r['page'],[]).append(r)
 scorer=ContextScorer('cuda');torch.set_num_threads(4);out=[];start=time.monotonic()
 for i,(page,rs) in enumerate(groups.items()):
  rs.sort(key=lambda r:r['line_index']);features=build_page_features(rs,local,scorer)
  out.append({'page':page}|features)
  if (i+1)%20==0:print(f'Context {domain} {i+1}/{len(groups)}, {time.monotonic()-start:.1f}s',flush=True)
 jsonl(dest,out);return out
def predictions(data,features,local,cross):
 mapping={id:text for page in features for id,text in zip(page['line_ids'],decode_page(page,local,cross))}
 return [{k:v for k,v in r.items() if k!='candidates'}|{'selected':mapping[r['id']],'local':max(r['candidates'],key=lambda c:score(c,local))['text']} for r in data]
def select():
 if (ROOT/'results/frozen.json').exists():raise RuntimeError('V5 already frozen')
 write(ROOT/'results/selection_protocol.json',{'local_grid':LOCAL_GRID,'cross_grid':CROSS_GRID,'criterion':'Aggregate natural handwriting validation CER, 1368 lines, 24 writers; no test/personal tuning','fixed_lm_weights':V4_CONFIG,'scales':SCALES,'search_topk':12,'beam_width':32,'page_states_per_line':TOP_K,'previous_characters':CONTEXT_CHARS,'cross_ties':'lower weight, higher change penalty'})
 data=scored('val');assert len(data)==1368
 for r in data:
  for c in r['candidates']:c['edits']=edit_counts(r['reference'],c['text'])
 local_results=[]
 for cfg in LOCAL_GRID:
  selected=[max(r['candidates'],key=lambda c:score(c,cfg)) for r in data]
  local_results.append({'config':cfg,'metrics':aggregate(selected)})
 best_local=min(local_results,key=lambda r:(r['metrics']['distance'],r['config']['optical']!='base',-r['config']['change_penalty']))
 write(ROOT/'results/local_selection.json',{'selected':best_local,'all':local_results})
 print('Local selection '+json.dumps(best_local),flush=True)
 features=page_features('val',data,best_local['config']);cross_results=[]
 for cfg in CROSS_GRID:
  pred=predictions(data,features,best_local['config'],cfg)
  rs=[{'edits':edit_counts(r['reference'],r['selected'])} for r in pred]
  cross_results.append({'config':cfg,'metrics':aggregate(rs)})
 best_cross=min(cross_results,key=lambda r:(r['metrics']['distance'],r['config']['weight'],-r['config']['change_penalty']))
 winner=predictions(data,features,best_local['config'],best_cross['config']);jsonl(ROOT/'results/validation_predictions.jsonl',winner)
 baseline={m:aggregate([{'edits':edit_counts(r['reference'],r[m])} for r in winner]) for m in ['v4','legacy','greedy','local']}
 oracle=sum(min(c['edits']['distance'] for c in r['candidates']) for r in data);original_oracle=sum(min(c['edits']['distance'] for c in r['candidates'] if c['original']) for r in data)
 write(ROOT/'results/validation_comparison.json',{'selected':best_cross,'local':best_local,'baseline':baseline,'cross_all':cross_results,'oracle_errors':{'v4_candidates':original_oracle,'v5_candidates':oracle},'reference_chars':sum(len(r['reference']) for r in data)})
 config={'segmentation':{'backend':'local_v1'},'decoder':{'mode':'v5','local':best_local['config'],'cross':best_cross['config']}}
 write(ROOT/'config.json',config)
 files=['config.json','common.py','engine.py','language.py','v4_decoder.py','legacy_decoder.py','visual.py','model.py','metrics.py','data.py','segment.py','segment_v1.py','recognizer.py','predict_page.py','generate.py','pipeline.py']
 deps=[ROOT/'models/best.pt',ROOT/'vocab.json',ROOT/'models/training_trigram.pkl',ROOT/'models/broad_trigram.pkl',ROOT/'models/language_best.pt',ROOT/'lm_vocab.json']
 write(ROOT/'results/frozen.json',{'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{f:sha(ROOT/f) for f in files},'dependencies':{str(p):sha(p) for p in deps},'config':config,'personal_or_test_used_for_selection':False,'visual_and_language_weights_unchanged':True})
 print('Selected '+json.dumps(read(ROOT/'results/validation_comparison.json')),flush=True)
if __name__=='__main__':select()
