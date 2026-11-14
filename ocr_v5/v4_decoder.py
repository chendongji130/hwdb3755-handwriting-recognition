"""Image-supported N-best decoding with exact CTC scores and trained LM features."""
import math
import numpy as np
from legacy_decoder import logadd,NEG_INF,render,CharacterTrigram
from language import MixedTrigram

# Fixed before looking at OCR validation or personal scan results.
GENERATION=[{'mix':0.,'weight':.6,'beam':16},
            {'mix':1.,'weight':.6,'beam':16},
            {'mix':.5,'weight':.8,'beam':16}]
def nbest(frames,tokens,beam_width=16,lm=None,lm_weight=0.):
 beams={(): (0.,NEG_INF)};bonus=lm_weight*math.log(len(tokens)-1)
 for ids,values,blank in zip(frames['ids'].tolist(),frames['values'].tolist(),frames['blank'].tolist()):
  nxt={}
  for prefix,(pb,pnb) in beams.items():
   total=logadd(pb,pnb);entry=nxt.setdefault(prefix,[NEG_INF,NEG_INF]);entry[0]=logadd(entry[0],total+blank)
   a=prefix[-2] if len(prefix)>1 else -1;b=prefix[-1] if prefix else -1
   for c,optical in zip(ids,values):
    if c==b:entry[1]=logadd(entry[1],pnb+optical);source=pb
    else:source=total
    if source==NEG_INF:continue
    language=lm.score(a,b,c)*lm_weight+bonus if lm_weight else 0.
    target=nxt.setdefault(prefix+(c,),[NEG_INF,NEG_INF]);target[1]=logadd(target[1],source+optical+language)
  beams=dict(sorted(nxt.items(),key=lambda item:logadd(*item[1]),reverse=True)[:beam_width])
 return [p for p,_ in sorted(beams.items(),key=lambda item:logadd(*item[1]),reverse=True)]
def sequence_lm(ids,lm):
 a=b=-1;score=0.
 for c in ids:score+=lm.score(a,b,c);a,b=b,c
 return score
def exact_ctc(logp,seqs):
 """Vectorized float64 forward marginal over every valid CTC alignment."""
 k=len(seqs);lengths=np.array([2*len(s)+1 for s in seqs]);smax=max(lengths)
 labels=np.zeros((k,smax),dtype=np.int64)
 for i,s in enumerate(seqs):labels[i,1:2*len(s):2]=s
 valid=np.arange(smax)[None,:]<lengths[:,None]
 skip=np.zeros_like(valid);skip[:,2:]=(labels[:,2:]!=0)&(labels[:,2:]!=labels[:,:-2]);skip &=valid
 alpha=np.full((k,smax),-np.inf);alpha[:,0]=0.
 for frame in logp:
  one=np.full_like(alpha,-np.inf);one[:,1:]=alpha[:,:-1]
  two=np.full_like(alpha,-np.inf);two[:,2:]=alpha[:,:-2];two[~skip]=-np.inf
  alpha=np.logaddexp(np.logaddexp(alpha,one),two)+frame[labels];alpha[~valid]=-np.inf
 end=alpha[np.arange(k),lengths-1];previous=np.where(lengths>1,alpha[np.arange(k),np.maximum(0,lengths-2)],-np.inf)
 return np.logaddexp(end,previous)
def make_candidates(logp,frames,greedy,tokens,old,broad):
 lookup={c:i for i,c in enumerate(tokens) if i>1};sequences={tuple(lookup.get(c,1) for c in greedy)}
 legacy=nbest(frames,tokens,8,old,.2)[0];sequences.add(legacy)
 for c in GENERATION:
  lm=old if c['mix']==0 else broad if c['mix']==1 else MixedTrigram(old,broad,c['mix'])
  sequences.update(nbest(frames,tokens,c['beam'],lm,c['weight']))
 seqs=sorted(sequences);optical=exact_ctc(logp,seqs);out=[]
 for ids,p in zip(seqs,optical):
  if not np.isfinite(p):continue
  out.append({'text':render(ids,tokens),'ids':list(ids),'optical':float(p),'old_lm':sequence_lm(ids,old),'broad_lm':sequence_lm(ids,broad),'length':len(ids)})
 return out,render(legacy,tokens)
def total_score(c,config,vocab_size):
 bonus=math.log(vocab_size-1)
 return (c['optical']+config.get('old_weight',0)*(c['old_lm']+c['length']*bonus)
   +config.get('broad_weight',0)*(c['broad_lm']+c['length']*bonus)
   +config.get('neural_weight',0)*(c.get('neural_lm',0)+(c['length']+1)*bonus))
def choose(candidates,config,vocab_size):
 return max(candidates,key=lambda c:total_score(c,config,vocab_size))
