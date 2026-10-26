"""Exactly the same single-character preprocessing for training and inference."""
import numpy as np
from PIL import Image,ImageOps

def prepare_image(image):
    image=ImageOps.exif_transpose(image).convert('L')
    image.thumbnail((56,56),Image.Resampling.BILINEAR)
    canvas=Image.new('L',(64,64),255)
    canvas.paste(image,((64-image.width)//2,(64-image.height)//2))
    return 255-np.asarray(canvas,dtype=np.uint8)
