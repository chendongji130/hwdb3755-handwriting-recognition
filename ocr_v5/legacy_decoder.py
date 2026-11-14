"""Token-ID CTC prefix search; adapted from Samuel's trigram/beam approach.

Blank 0 and unknown 1 remain distinct. No dictionary substitution or reference
text is used during decoding. Candidate pruning makes this approximate search.
"""
from collections import Counter
from functools import lru_cache
import math
import numpy as np

NEG_INF=-math.inf
def logadd(a,b):
    if a==NEG_INF:return b
    if b==NEG_INF:return a
    if a<b:a,b=b,a
    return a+math.log1p(math.exp(b-a))

class CharacterTrigram:
    def __init__(self,texts,tokens):
        self.tokens=tokens;self.size=len(tokens)-1
        lookup={c:i for i,c in enumerate(tokens) if i>1}
        self.uni=Counter();self.bi=Counter();self.tri=Counter();self.ctx1=Counter();self.ctx2=Counter()
        for text in texts:
            a=b=-1
            for char in text:
                c=lookup.get(char,1)
                self.uni[c]+=1;self.bi[b,c]+=1;self.tri[a,b,c]+=1
                self.ctx1[b]+=1;self.ctx2[a,b]+=1;a,b=b,c
        self.total=sum(self.uni.values())
        if not self.total:raise ValueError('Empty language model training text')

    @lru_cache(maxsize=500_000)
    def score(self,a,b,c):
        p1=(self.uni[c]+.1)/(self.total+.1*self.size)
        p2=(self.bi[b,c]+5*p1)/(self.ctx1[b]+5)
        p3=(self.tri[a,b,c]+5*p2)/(self.ctx2[a,b]+5)
        return math.log(.1*p1+.3*p2+.6*p3)

def sparse_frames(log_probs,top_k=6):
    array=np.asarray(log_probs,dtype=np.float32)
    k=min(top_k,array.shape[1]-1)
    ids=np.argpartition(array[:,1:],-k,axis=1)[:,-k:]+1
    values=np.take_along_axis(array,ids,axis=1)
    order=np.argsort(-values,axis=1,kind='stable')
    return {'ids':np.take_along_axis(ids,order,axis=1).astype(np.int32),
            'values':np.take_along_axis(values,order,axis=1),'blank':array[:,0].copy()}

def render(prefix,tokens):return ''.join('\ufffd' if i==1 else tokens[i] for i in prefix)

def prefix_search(frames,tokens,*,beam_width=8,lm=None,lm_weight=0.):
    if beam_width<1:raise ValueError('beam_width must be positive')
    if lm_weight and lm is None:raise ValueError('Language model required for nonzero LM weight')
    beams={(): (0.,NEG_INF)};bonus=lm_weight*math.log(len(tokens)-1)
    # Convert NumPy scalars once rather than in the inner beam/candidate loop.
    for ids,values,blank in zip(frames['ids'].tolist(),frames['values'].tolist(),frames['blank'].tolist()):
        nxt={}
        for prefix,(pb,pnb) in beams.items():
            total=logadd(pb,pnb)
            entry=nxt.setdefault(prefix,[NEG_INF,NEG_INF]);entry[0]=logadd(entry[0],total+blank)
            a=prefix[-2] if len(prefix)>1 else -1;b=prefix[-1] if prefix else -1
            for c,optical in zip(ids,values):
                if c==b:
                    entry[1]=logadd(entry[1],pnb+optical);source=pb
                else:source=total
                if source==NEG_INF:continue
                language=lm.score(a,b,c)*lm_weight+bonus if lm_weight else 0.
                target=nxt.setdefault(prefix+(c,),[NEG_INF,NEG_INF])
                target[1]=logadd(target[1],source+optical+language)
        beams=dict(sorted(nxt.items(),key=lambda item:logadd(*item[1]),reverse=True)[:beam_width])
    return render(max(beams,key=lambda prefix:logadd(*beams[prefix])),tokens)
