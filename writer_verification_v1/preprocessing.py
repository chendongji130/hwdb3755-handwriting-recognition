"""Shared source-independent normalization for dark isolated characters."""
import cv2
import numpy as np
from PIL import Image, ImageOps

def prepare_image(image):
    if isinstance(image, Image.Image):
        gray=np.array(ImageOps.exif_transpose(image).convert('L'))
    else:
        gray=np.asarray(image,dtype=np.uint8)
    if gray.ndim!=2 or min(gray.shape)<3:raise ValueError('Expected a single grayscale character')
    threshold,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    ys,xs=np.nonzero(mask)
    if len(xs)<8:raise ValueError('No legible foreground')
    ink=mask[ys.min():ys.max()+1,xs.min():xs.max()+1]
    h,w=ink.shape;scale=56/max(h,w);nw=max(1,round(w*scale));nh=max(1,round(h*scale))
    ink=cv2.resize(ink,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    out=np.zeros((64,64),dtype=np.uint8);x=(64-nw)//2;y=(64-nh)//2;out[y:y+nh,x:x+nw]=ink
    return out

def augment_image(image,rng):
    angle=float(rng.uniform(-5,5));scale=float(rng.uniform(.94,1.06))
    matrix=cv2.getRotationMatrix2D((31.5,31.5),angle,scale)
    matrix[:,2]+=rng.uniform(-2,2,size=2)
    return cv2.warpAffine(image,matrix,(64,64),flags=cv2.INTER_LINEAR,borderValue=0)
