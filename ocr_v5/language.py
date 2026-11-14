"""A small trained causal character GRU, plus a broad-corpus n-gram expert."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch
from torch import nn
import numpy as np,math,pickle
from functools import lru_cache
from legacy_decoder import CharacterTrigram
from common import *
class CharGRU(nn.Module):
 def __init__(self,vocab,embedding=192,hidden=384,layers=2):
  super().__init__();self.embedding=nn.Embedding(vocab,embedding,padding_idx=0)
  self.gru=nn.GRU(embedding,hidden,layers,batch_first=True,dropout=0.)
  self.dropout=nn.Dropout(.15);self.output=nn.Linear(hidden,vocab)
 def forward(self,x):
  h,_=self.gru(self.embedding(x));return self.output(self.dropout(h))
class MixedTrigram:
 def __init__(self,old,broad,mix):self.old=old;self.broad=broad;self.mix=mix
 @lru_cache(maxsize=300000)
 def score(self,a,b,c):
  if self.mix==0:return self.old.score(a,b,c)
  if self.mix==1:return self.broad.score(a,b,c)
  return float(np.logaddexp(math.log1p(-self.mix)+self.old.score(a,b,c),math.log(self.mix)+self.broad.score(a,b,c)))
def load_ngrams():
 with (ROOT/'models/training_trigram.pkl').open('rb') as f:old=pickle.load(f)
 with (V4/'models/broad_trigram.pkl').open('rb') as f:broad=pickle.load(f)
 return old,broad
class NeuralScorer:
 def __init__(self,device='cuda'):
  self.device=device;v=read(V4/'lm_vocab.json');self.mapping={c:i for i,c in enumerate(v['tokens']) if i>1};self.bos=v['bos'];self.eos=v['eos']
  cp=torch.load(V4/'models/language_best.pt',map_location='cpu',weights_only=False)
  self.model=CharGRU(len(v['tokens'])).to(device);self.model.load_state_dict(cp['model']);self.model.eval()
 @torch.inference_mode()
 def score(self,texts,batch_size=256):
  # Sum causal log probabilities including EOS. Explicit length feature is tuned separately.
  out=[]
  for start in range(0,len(texts),batch_size):
   seqs=[[self.bos]+[self.mapping.get(c,1) for c in t]+[self.eos] for t in texts[start:start+batch_size]]
   a=np.zeros((len(seqs),max(map(len,seqs))),dtype=np.int64)
   for j,s in enumerate(seqs):a[j,:len(s)]=s
   x=torch.tensor(a,device=self.device)
   # FP32 GRU avoids Windows cuDNN low-precision recurrent limitations.
   logits=self.model(x[:,:-1]);lp=logits.log_softmax(-1).gather(-1,x[:,1:,None]).squeeze(-1)
   out.extend((lp*(x[:,1:]!=0)).sum(-1).cpu().tolist())
  return out
