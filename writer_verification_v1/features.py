"""Frozen 512-dimensional features from the previously trained character CNN."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
from pathlib import Path
import numpy as np
import torch
from encoder import CharacterCNN

class FeatureExtractor:
    def __init__(self,checkpoint,device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(8)
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
        saved=torch.load(Path(checkpoint),map_location='cpu',weights_only=False)
        model=CharacterCNN(len(saved['classes']));model.load_state_dict(saved['model']);model.eval()
        self.model=torch.nn.Sequential(model.features,*list(model.classifier.children())[:-2]).to(self.device).eval()
        for parameter in self.model.parameters():parameter.requires_grad_(False)
    @torch.inference_mode()
    def transform(self,images,batch_size=128):
        out=[]
        for start in range(0,len(images),batch_size):
            tensor=torch.from_numpy(np.ascontiguousarray(images[start:start+batch_size])).to(self.device).float()[:,None]/255
            out.append(self.model(tensor).cpu().numpy())
        return np.concatenate(out)
