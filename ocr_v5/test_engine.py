import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch,numpy as np,itertools
from common import *
from engine import *
def main():
 rng=np.random.default_rng(371);cases=0
 for _ in range(20):
  states=[[{'text':chr(97+j),'length':1,'optical':rng.normal(size=3).tolist(),'old_lm':float(rng.normal()),'neural_lm':float(rng.normal()),'v4_edit_distance':0} for j in range(3)] for i in range(3)]
  local={'optical':'prob50','change_penalty':.3};states=[sorted(cs,key=lambda c:score(c,local),reverse=True) for cs in states]
  f={'states':states,'conditional':[rng.normal(size=(3,3)).tolist() for i in range(2)]}
  cross={'weight':.5,'change_penalty':.5};found=decode_page(f,local,cross)
  def value(ids):
   total=sum(score(states[i][j],local)-.5*(states[i][j]['text']!=states[i][0]['text']) for i,j in enumerate(ids))
   for i in [1,2]:total+=.5*.4*(f['conditional'][i-1][ids[i-1]][ids[i]]-states[i][ids[i]]['neural_lm'])
   return total
  wanted=max(itertools.product(range(3),repeat=3),key=value)
  assert found==[states[i][j]['text'] for i,j in enumerate(wanted)]
  assert decode_page(f,local,{'weight':0.,'change_penalty':0.})==[cs[0]['text'] for cs in states];cases+=1
 scorer=ContextScorer('cuda');texts=['今天的实验结果','文字识别需要图像和上下文','普通的中文句子']
 a=scorer.score(texts);b=scorer.conditional([('',t) for t in texts]);np.testing.assert_allclose(a,b,rtol=1e-4,atol=1e-3)
 # Conditional score equals joint minus prefix contribution, with no prefix EOS.
 pairs=[('中文','测试'),('前面的文字','后续内容')];out=scorer.conditional(pairs)
 direct=[]
 with torch.inference_mode():
  seqs=[[scorer.bos]+[scorer.mapping.get(c,1) for c in prefix+text]+[scorer.eos] for prefix,text in pairs]
  a=np.zeros((len(seqs),max(map(len,seqs))),dtype=np.int64)
  for i,s in enumerate(seqs):a[i,:len(s)]=s
  x=torch.tensor(a,device='cuda');lp=scorer.model(x[:,:-1]).log_softmax(-1).gather(-1,x[:,1:,None]).squeeze(-1)
  for i,(prefix,text) in enumerate(pairs):direct.append(float(lp[i,len(prefix):len(seqs[i])-1].sum()))
 np.testing.assert_allclose(out,direct,rtol=1e-6,atol=1e-6)
 write(ROOT/'qa/engine_checks.json',{'passed':True,'dynamic_programming_exhaustive_cases':cases,'zero_context_equals_local':True,'empty_prefix_equals_single_line':True,'conditional_masks_correct':True})
 print('Engine checks passed',flush=True)
if __name__=='__main__':main()
