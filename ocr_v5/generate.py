import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch,numpy as np,cv2,argparse,time
from concurrent.futures import ProcessPoolExecutor
from common import *
from engine import encode_views,candidates,Visual,load_ngrams
from data import Dataset
def init():
 global TOKENS,OLD,BROAD
 torch.set_num_threads(1);TOKENS=read(DATA_BASE/'vocab.json')['tokens'];OLD,BROAD=load_ngrams()
def work(payload):
 r,views=payload;cs,legacy=candidates(views,TOKENS,OLD,BROAD)
 return r|{'greedy':views[0]['greedy'],'legacy':legacy,'view_greedys':[v['greedy'] for v in views],'candidates':cs}
def images(domain):
 if domain in ['val','test','synthetic']:
  ds=Dataset('val' if domain=='val' else 'test',domain=='synthetic')
  for i,r in enumerate(ds.rows):
   yield {'id':r['id'],'page':r.get('page',r['id']),'line_index':r.get('line_index',0),'writer':r['writer'],'reference':r['text']},255-ds.image(i)[:,8:-8]
 elif domain=='pages':
  for r in rows(V2/'results/test_predictions.jsonl'):
   for i,line in enumerate(r['lines']):
    p=V2/'outputs'/r['id']/f'line_{i:02d}.png'
    yield {'id':r['id']+f'/{i:02d}','page':r['id'],'line_index':i,'image':str(p)},cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),0)
 elif domain=='personal':
  for page in ['page1','page2']:
   for p in sorted((DATA_BASE/'personal/predictions'/page).glob('line_*.png')):
    if p.name=='line_detection.png':continue
    i=int(p.stem.split('_')[-1]);yield {'id':page+f'/{i:02d}','page':page,'line_index':i,'image':str(p)},cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('domain',choices=['val','test','synthetic','pages','personal']);args=ap.parse_args();domain=args.domain
 if domain!='val':verify_frozen()
 out=ROOT/'cache'/f'{domain}_candidates.jsonl';out.parent.mkdir(exist_ok=True);done={r['id'] for r in rows(out)} if out.exists() else set()
 rec=Visual(decoder_config={'mode':'greedy'});torch.set_num_threads(3);count=len(done);start=time.monotonic()
 with ProcessPoolExecutor(max_workers=8,initializer=init) as pool,out.open('a',encoding='utf-8') as f:
  queue=[]
  def drain():
   nonlocal count
   r=queue.pop(0).result();f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();count+=1
   if count%100==0:print(f'{domain} {count}, {time.monotonic()-start:.1f}s',flush=True)
  for r,im in images(domain):
   if r['id'] in done:continue
   queue.append(pool.submit(work,(r,encode_views(rec,im))))
   if len(queue)>=20:drain()
  while queue:drain()
 print(f'Completed {domain}: {count}',flush=True)
if __name__=='__main__':main()
