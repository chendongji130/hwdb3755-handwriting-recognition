"""Portable paths, fonts and audited DGRL annotation generation for the release."""
import os
import json
import hashlib
from pathlib import Path
from PIL import ImageFont

ROOT=Path(__file__).resolve().parent
DATA_ROOT=Path(os.environ.get('HWDB_DATA_ROOT',str(ROOT.parent))).resolve()


def validate_models(model_root,routes=('a','b')):
    expected=json.loads((ROOT/'configs/recognizer_assets.json').read_text(encoding='utf-8'))
    for route in routes:
        base=model_root/('segmentation/runtime' if route=='a' else 'crnn_ctc')
        for name,digest in expected[route].items():
            path=base/name
            if not path.is_file():raise FileNotFoundError(f'Missing frozen recognizer asset: {path}')
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            if actual!=digest:raise ValueError(f'Recognizer asset differs from tested version: {path}')


def font(size=24):
    try:return ImageFont.truetype('arial.ttf',size)
    except OSError:return ImageFont.load_default(size=size)


def annotation(page,row):
    lines=[]
    for line in page['lines']:
        valid=bool(line.text) and not line.invalid_indices
        lines.append({'line_id':f"{Path(row['source']).stem}-L{line.index:03d}",
                      'line_index':line.index,'order_gt':line.index,
                      'bbox_xyxy':[line.left,line.top,line.left+line.width,line.top+line.height],
                      'text':line.text,'valid_for_text_scoring':valid,
                      'invalid_label_indices':line.invalid_indices,'raw_codes':line.raw_codes})
    return {'schema_version':1,'page_id':row['page_id'],'source':row['source'],
            'coordinate_system':'original_page_xyxy_half_open','width':page['width'],'height':page['height'],
            'order_policy':'DGRL original line_index; GT only',
            'valid_for_page_cer':all(l['valid_for_text_scoring'] for l in lines),'lines':lines}
