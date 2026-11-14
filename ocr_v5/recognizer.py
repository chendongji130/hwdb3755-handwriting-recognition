from common import *
from engine import *
from metrics import edit_counts
class LineRecognizer:
 def __init__(self,device=None,decoder_config=None):
  self.visual=Visual(device=device,decoder_config={'mode':'greedy'});self.device=self.visual.device;self.tokens=self.visual.tokens
  self.config=decoder_config or read(ROOT/'config.json')['decoder'];self.old=self.broad=self.neural=None
  if self.config.get('mode')!='greedy':self.old,self.broad=load_ngrams();self.neural=ContextScorer(self.device)
 def predict_lines(self,images):
  rs=[]
  for i,im in enumerate(images):
   views=encode_views(self.visual,im)
   if self.config.get('mode')=='greedy':rs.append({'id':str(i),'greedy':views[0]['greedy'],'prediction':views[0]['greedy']});continue
   cs,legacy=candidates(views,self.tokens,self.old,self.broad)
   for c,s in zip(cs,self.neural.score([c['text'] for c in cs],128)):c['neural_lm']=s
   v4=max([c for c in cs if c['original']],key=lambda c:score(c,{'optical':'base','change_penalty':0}))['text']
   for c in cs:c['v4_edit_distance']=edit_counts(v4,c['text'])['distance']
   rs.append({'id':str(i),'greedy':views[0]['greedy'],'v4':v4,'candidates':cs})
  if self.config.get('mode')=='greedy':return rs
  features=build_page_features(rs,self.config['local'],self.neural)
  chosen=decode_page(features,self.config['local'],self.config['cross'])
  return [{'id':r['id'],'greedy':r['greedy'],'v4':r['v4'],'local':features['states'][i][0]['text'],'prediction':p} for i,(r,p) in enumerate(zip(rs,chosen))]
