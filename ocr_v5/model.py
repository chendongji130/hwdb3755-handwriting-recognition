"""Transferred 8-convolution encoder + two-layer bidirectional LSTM + CTC head."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

class CRNN(nn.Module):
    def __init__(self,num_classes,hidden=256):
        super().__init__();blocks=[];previous=1
        for i,channels in enumerate([32,64,128,192]):
            blocks.extend([nn.Conv2d(previous,channels,3,padding=1,bias=False),nn.BatchNorm2d(channels),nn.ReLU(),
                           nn.Conv2d(channels,channels,3,padding=1,bias=False),nn.BatchNorm2d(channels),nn.ReLU(),
                           nn.MaxPool2d(2 if i<3 else (2,1))]);previous=channels
        self.features=nn.Sequential(*blocks)
        self.projection=nn.Sequential(nn.Linear(192*4,256),nn.LayerNorm(256),nn.GELU())
        # cuDNN recurrent dropout crashes this Windows runtime on shutdown.
        # Keep regularization in the explicit output dropout instead.
        self.rnn=nn.LSTM(256,hidden,num_layers=2,bidirectional=True,batch_first=True,dropout=0)
        self.dropout=nn.Dropout(.15);self.classifier=nn.Linear(hidden*2,num_classes)
    def forward(self,images,widths):
        features=self.features(images).permute(0,3,1,2).flatten(2)
        features=self.projection(features)
        lengths=widths//8
        # Packed sequences prevent padded background from entering backward LSTM context.
        with torch.autocast(device_type=images.device.type,enabled=False):
            packed=pack_padded_sequence(features.float(),lengths.cpu(),batch_first=True,enforce_sorted=False)
            encoded,_=self.rnn(packed)
            encoded,_=pad_packed_sequence(encoded,batch_first=True,total_length=features.shape[1])
        return self.classifier(self.dropout(encoded)),lengths

    def initialize_encoder(self,checkpoint):
        source=torch.load(checkpoint,map_location='cpu',weights_only=False)['model']
        state=self.state_dict();copied=[]
        for key in state:
            if key.startswith('features.'):
                assert state[key].shape==source[key].shape
                state[key]=source[key].clone();copied.append(key)
        self.load_state_dict(state);return copied

def greedy_decode(logits,lengths,tokens):
    indices=logits.argmax(-1).detach().cpu().tolist();texts=[]
    for path,length in zip(indices,lengths.tolist()):
        previous=-1;chars=[]
        for index in path[:length]:
            if index!=0 and index!=previous:chars.append('\ufffd' if index==1 else tokens[index])
            previous=index
        texts.append(''.join(chars))
    return texts
