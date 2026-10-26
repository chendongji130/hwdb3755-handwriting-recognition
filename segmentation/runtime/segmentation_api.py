"""Thin teammate API; frozen algorithm/model files are not modified.

Load the original model/preprocessing modules under private names so a teammate's
own `model.py` does not accidentally replace the tested CharacterCNN.
Initialize before starting threads, reuse one engine per worker process.
"""
from pathlib import Path
from contextlib import contextmanager
import importlib.util
import itertools
import sys
import threading
from PIL import Image
import numpy as np

_LOCK=threading.Lock()
_IDS=itertools.count()

@contextmanager
def _temporary_modules(bindings):
    absent=object();previous={key:sys.modules.get(key,absent) for key in bindings}
    sys.modules.update(bindings)
    try:yield
    finally:
        for key,value in previous.items():
            if value is absent:sys.modules.pop(key,None)
            else:sys.modules[key]=value

def _module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

class SegmentationRecognizer:
    def __init__(self,device='cpu',model_dir=None):
        self.model_dir=Path(model_dir) if model_dir else Path(__file__).resolve().parent
        with _LOCK:
            prefix=f'_segmentation_handoff_{next(_IDS)}'
            preprocessing=_module(prefix+'_preprocessing',self.model_dir/'preprocessing.py')
            with _temporary_modules({'preprocessing':preprocessing}):
                model=_module(prefix+'_model',self.model_dir/'model.py')
            with _temporary_modules({'preprocessing':preprocessing,'model':model}):
                self._runtime=_module(prefix+'_pipeline',self.model_dir/'pipeline.py')
            self.config=self._runtime.initialize(self.model_dir,device)

    @staticmethod
    def _image(image):
        if isinstance(image,Image.Image):return image.convert('L')
        if isinstance(image,np.ndarray):
            if image.dtype!=np.uint8 or image.ndim not in (2,3):
                raise ValueError('NumPy image must be uint8 grayscale HxW or RGB HxWx3')
            if image.ndim==3 and image.shape[2]!=3:raise ValueError('Expected RGB three-channel image')
            return Image.fromarray(image).convert('L')
        with Image.open(image) as im:return im.convert('L')

    def recognize_line(self,image,line_id=None,return_crops=False):
        image=self._image(image)
        prediction=self._runtime.recognize_line(image,self.config['setting'])
        result={**prediction,'boxes':[list(box) for box in prediction['boxes']]}
        if line_id is not None:result['line_id']=line_id
        if return_crops:result['crops']=[image.crop(tuple(box)) for box in result['boxes']]
        return result

    @staticmethod
    def boxes_to_page(boxes,line_left,line_top):
        return [[x0+line_left,y0+line_top,x1+line_left,y1+line_top] for x0,y0,x1,y1 in boxes]
