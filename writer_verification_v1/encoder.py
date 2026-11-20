"""Image model and preprocessing shared by training and inference."""
import torch
from torch import nn
from preprocessing import prepare_image

class CharacterCNN(nn.Module):
    def __init__(self,n_classes=3755):
        super().__init__()
        blocks=[];previous=1
        for channels in [32,64,128,192]:
            blocks.extend([nn.Conv2d(previous,channels,3,padding=1,bias=False),nn.BatchNorm2d(channels),nn.ReLU(),
                           nn.Conv2d(channels,channels,3,padding=1,bias=False),nn.BatchNorm2d(channels),nn.ReLU(),nn.MaxPool2d(2)])
            previous=channels
        self.features=nn.Sequential(*blocks)
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(192*4*4,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,n_classes))
    def forward(self,x):return self.classifier(self.features(x))

def augment(x):
    n=x.shape[0]; device=x.device
    angle=(torch.rand(n,device=device)*2-1)*8*torch.pi/180
    scale=.9+.2*torch.rand(n,device=device)
    matrix=torch.zeros((n,2,3),device=device)
    matrix[:,0,0]=torch.cos(angle)*scale;matrix[:,0,1]=-torch.sin(angle)*scale
    matrix[:,1,0]=torch.sin(angle)*scale;matrix[:,1,1]=torch.cos(angle)*scale
    matrix[:,:,2]=(torch.rand((n,2),device=device)*2-1)*.08
    grid=torch.nn.functional.affine_grid(matrix,x.shape,align_corners=False)
    return torch.nn.functional.grid_sample(x,grid,align_corners=False,padding_mode='zeros')
