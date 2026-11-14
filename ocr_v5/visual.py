"""Frozen packed-sequence CRNN with validation-selected context decoding."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch
import cv2,numpy as np,pickle
from common import BASE as ROOT,read as read_json
from model import CRNN,greedy_decode
from legacy_decoder import CharacterTrigram,sparse_frames,prefix_search

def prepare_image(image):
    h,w=image.shape;width=max(8,round(w*64/h))
    if width>8192:raise ValueError('Detected line is too wide for the recognizer')
    resized=cv2.resize(image,(width,64),interpolation=cv2.INTER_AREA if h>64 else cv2.INTER_LINEAR)
    return np.pad(255-resized,((0,0),(8,8)),constant_values=0)

class LineRecognizer:
    def __init__(self,device=None,decoder_config=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(8);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=True
        saved=torch.load(ROOT/'models/best.pt',map_location='cpu',weights_only=False)
        self.tokens=saved['tokens'];self.epoch=saved['epoch']
        self.model=CRNN(len(self.tokens)).to(self.device);self.model.load_state_dict(saved['model']);self.model.eval()
        if self.device=='cuda':self.model.to(memory_format=torch.channels_last)
        self.config=decoder_config or (read_json(ROOT/'config.json')['decoder'] if (ROOT/'config.json').exists() else {'mode':'greedy'})
        self.lm=None
        if self.config.get('lm_weight',0):self.load_lm()

    def load_lm(self):
        if self.lm is None:
            with (ROOT/'models/training_trigram.pkl').open('rb') as f:self.lm=pickle.load(f)
        return self.lm

    @torch.inference_mode()
    def encode(self,image):
        a=prepare_image(image);w=a.shape[1];a=np.pad(a,((0,0),(0,(-w)%32)))
        x=torch.from_numpy(a.copy())[None,None].to(self.device).float()/255
        if self.device=='cuda':x=x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device,dtype=torch.bfloat16,enabled=self.device=='cuda'):
            logits,lengths=self.model(x,torch.tensor([w]))
        greedy=greedy_decode(logits,lengths,self.tokens)[0]
        log_probs=logits[0,:int(lengths[0])].float().log_softmax(-1).cpu().numpy()
        return sparse_frames(log_probs,6),greedy

    def decode(self,frames,greedy,config=None):
        c=config or self.config
        if c.get('mode','greedy')=='greedy':return greedy
        weight=c.get('lm_weight',0.)
        return prefix_search(frames,self.tokens,beam_width=c.get('beam_width',8),
                             lm=self.load_lm() if weight else None,lm_weight=weight)

    def predict(self,image):
        frames,greedy=self.encode(image);return self.decode(frames,greedy)
