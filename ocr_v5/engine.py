"""Fixed multiview generation and pairwise cross-line conditional GRU decoding."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch,numpy as np,cv2,math
from common import *
from visual import LineRecognizer as Visual,prepare_image
from model import greedy_decode
from language import NeuralScorer,MixedTrigram,load_ngrams
from legacy_decoder import sparse_frames,render
from v4_decoder import nbest,exact_ctc,sequence_lm,make_candidates as original_candidates,total_score as v4_score
from metrics import edit_counts
SCALES=[1.,.75,1.25]
OPTICAL_MODES=['base','prob50','prob33','log50','log33']
LOCAL_GRID=[{'optical':'base','change_penalty':0.,'v4_only':True}]+[{'optical':m,'change_penalty':p} for m in OPTICAL_MODES for p in [0.,.3,.6]]
CROSS_GRID=[{'weight':w,'change_penalty':p} for w in [0.,.25,.5,1.] for p in [0.,.5,1.]]
V4_CONFIG={'old_weight':.3,'broad_weight':0.,'neural_weight':.4}
TOP_K=12
CONTEXT_CHARS=24
@torch.inference_mode()
def encode_views(rec,image):
 prepared=prepare_image(image);views=[]
 for scale in SCALES:
  if scale==1:a=prepared
  else:
   inner=prepared[:,8:-8];w=max(8,round(inner.shape[1]*scale));a=np.pad(cv2.resize(inner,(w,64),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR),((0,0),(8,8)))
  width=a.shape[1];a=np.pad(a,((0,0),(0,(-width)%32)))
  x=torch.from_numpy(a.copy())[None,None].to(rec.device).float()/255
  if rec.device=='cuda':x=x.contiguous(memory_format=torch.channels_last)
  with torch.autocast(rec.device,dtype=torch.bfloat16,enabled=rec.device=='cuda'):logits,lengths=rec.model(x,torch.tensor([width]))
  lp=logits[0,:int(lengths[0])].float().log_softmax(-1).cpu().numpy();greedy=greedy_decode(logits,lengths,rec.tokens)[0]
  views.append({'logp':lp,'greedy':greedy})
 return views
def candidates(views,tokens,old,broad):
 base=views[0];v4,legacy=original_candidates(base['logp'],sparse_frames(base['logp'],6),base['greedy'],tokens,old,broad)
 seqs={tuple(c['ids']) for c in v4};original=seqs.copy();lookup={c:i for i,c in enumerate(tokens) if i>1};mixed=MixedTrigram(old,broad,.5)
 for view in views:
  seqs.add(tuple(lookup.get(c,1) for c in view['greedy']));frames=sparse_frames(view['logp'],12)
  for lm,w in [(old,.6),(broad,.6),(mixed,.8)]:seqs.update(nbest(frames,tokens,32,lm,w))
 seqs=sorted(seqs);scores=np.stack([exact_ctc(v['logp'],seqs) for v in views],axis=1);out=[]
 for ids,ops in zip(seqs,scores):
  if not np.isfinite(ops[0]):continue
  out.append({'text':render(ids,tokens),'optical':ops.tolist(),'old_lm':sequence_lm(ids,old),'length':len(ids),'original':ids in original})
 return out,legacy
def optical(c,mode):
 x=np.asarray(c['optical'],dtype=np.float64)
 if mode=='base':return float(x[0])
 weights=np.array([.5,.25,.25]) if mode.endswith('50') else np.full(3,1/3)
 if mode.startswith('log'):return float(np.dot(weights,x))
 return float(np.logaddexp.reduce(x+np.log(weights)))
def score(c,config):
 if config.get('v4_only') and not c['original']:return -math.inf
 b=math.log(3908);return optical(c,config['optical'])+.3*(c['old_lm']+c['length']*b)+.4*(c['neural_lm']+(c['length']+1)*b)-config['change_penalty']*c.get('v4_edit_distance',0)
def local_candidates(row,config):return sorted(row['candidates'],key=lambda c:score(c,config),reverse=True)[:TOP_K]
class ContextScorer(NeuralScorer):
 @torch.inference_mode()
 def conditional(self,pairs,batch_size=128):
  out=[]
  for start in range(0,len(pairs),batch_size):
   batch=pairs[start:start+batch_size];seqs=[];starts=[]
   for prefix,text in batch:
    prefix=prefix[-CONTEXT_CHARS:];seqs.append([self.bos]+[self.mapping.get(c,1) for c in prefix+text]+[self.eos]);starts.append(len(prefix))
   a=np.zeros((len(seqs),max(map(len,seqs))),dtype=np.int64)
   for j,s in enumerate(seqs):a[j,:len(s)]=s
   x=torch.tensor(a,device=self.device);lp=self.model(x[:,:-1]).log_softmax(-1).gather(-1,x[:,1:,None]).squeeze(-1)
   mask=(x[:,1:]!=0)&(torch.arange(x.shape[1]-1,device=self.device)[None,:]>=torch.tensor(starts,device=self.device)[:,None])
   out.extend((lp*mask).sum(-1).cpu().tolist())
  return out
def build_page_features(lines,local_config,scorer):
 states=[local_candidates(r,local_config) for r in lines];pairs=[];shapes=[]
 for i in range(1,len(states)):
  prev,cur=states[i-1],states[i];shapes.append((len(prev),len(cur)))
  pairs.extend((a['text'],b['text']) for a in prev for b in cur)
 values=scorer.conditional(pairs) if pairs else [];matrices=[];offset=0
 for shape in shapes:
  n=shape[0]*shape[1];matrices.append(np.array(values[offset:offset+n]).reshape(shape).tolist());offset+=n
 return {'line_ids':[r['id'] for r in lines],'states':states,'conditional':matrices}
def decode_page(features,local_config,cross_config):
 states=features['states']
 if not states:return []
 nodes=[]
 for cs in states:
  base=cs[0]['text'];nodes.append(np.array([score(c,local_config)-cross_config['change_penalty']*edit_counts(base,c['text'])['distance'] for c in cs]))
 dp=nodes[0];back=[]
 for i in range(1,len(states)):
  conditional=np.array(features['conditional'][i-1]);single=np.array([c['neural_lm'] for c in states[i]])
  edge=cross_config['weight']*.4*(conditional-single[None,:])
  matrix=dp[:,None]+edge;parents=matrix.argmax(axis=0);dp=matrix[parents,np.arange(len(states[i]))]+nodes[i];back.append(parents)
 j=int(dp.argmax());indices=[j]
 for parents in back[::-1]:j=int(parents[j]);indices.append(j)
 indices.reverse();return [cs[j]['text'] for cs,j in zip(states,indices)]
