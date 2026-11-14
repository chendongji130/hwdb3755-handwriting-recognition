import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch,cv2,numpy as np
from common import *
ROOT=DATA_BASE
OLD=DATA_ROOT/'hwdb21_crnn_ctc'

class Dataset:
    def __init__(self,split,synthetic=False):
        self.synthetic=synthetic;self.split=split
        base=ROOT/'cache'/f'synthetic_{split}' if synthetic else OLD/'cache'/split
        self.index=np.load(str(base)+'_index.npz');self.pixels=np.memmap(str(base)+'_pixels.bin',mode='r',dtype=np.uint8)
        self.widths=self.index['widths'];self.offsets=self.index['offsets'];self.lengths=self.index['lengths']
        self.rows=rows(ROOT/'cache'/f'synthetic_{split}.jsonl') if synthetic else rows(LINES/f'data/{split}.jsonl')
        if synthetic:self.labels=self.index['labels']
        else:
            mapping={c:i for i,c in enumerate(read(ROOT/'vocab.json')['tokens'])}
            # Remap original targets: newly covered validation characters no longer map to UNK.
            self.labels=np.array([mapping.get(c,1) for r in self.rows for c in r['text']],dtype=np.int64)
        self.label_offsets=np.r_[0,np.cumsum(self.lengths)]
        assert len(self.rows)==len(self.widths) and len(self.labels)==self.label_offsets[-1]
    def __len__(self):return len(self.rows)
    def image(self,i):return np.array(self.pixels[self.offsets[i]:self.offsets[i+1]].reshape(64,self.widths[i]),copy=True)
    def batch(self,ids,augment=False,rng=None):
        images=[];widths=[];targets=[];lengths=[]
        for i in ids:
            im=self.image(i)
            if augment:
                width=max(16,round(im.shape[1]*rng.uniform(.9,1.1)));im=cv2.resize(im,(width,64),interpolation=cv2.INTER_LINEAR)
                im=np.clip(im.astype(np.float32)*rng.uniform(.8,1.15),0,255).astype(np.uint8)
            images.append(im);widths.append(im.shape[1]);targets.extend(self.labels[self.label_offsets[i]:self.label_offsets[i+1]]);lengths.append(self.lengths[i])
        padded=((max(widths)+31)//32)*32;array=np.zeros((len(ids),1,64,padded),dtype=np.uint8)
        for j,im in enumerate(images):array[j,0,:,:im.shape[1]]=im
        return torch.from_numpy(array),torch.tensor(widths),torch.tensor(targets,dtype=torch.long),torch.tensor(lengths)
    def batches(self,batch_size,ids=None,rng=None):
        if ids is None:ids=np.arange(len(self))
        if rng is None:ids=ids[np.argsort(self.widths[ids],kind='stable')];return [ids[i:i+batch_size] for i in range(0,len(ids),batch_size)]
        ids=rng.permutation(ids);batches=[]
        for k in range(0,len(ids),batch_size*20):
            bucket=ids[k:k+batch_size*20];bucket=bucket[np.argsort(self.widths[bucket],kind='stable')]
            batches.extend(bucket[j:j+batch_size] for j in range(0,len(bucket),batch_size))
        rng.shuffle(batches);return batches
