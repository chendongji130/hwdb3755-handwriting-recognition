"""Predict an isolated, dark-on-light Chinese character image."""
from pathlib import Path
import argparse,json,sys
from PIL import Image
import torch
from model import CharacterCNN,prepare_image

ROOT=Path(__file__).resolve().parent
def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image',type=Path);p.add_argument('--cpu',action='store_true');args=p.parse_args()
    device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    saved=torch.load(ROOT/'models/best.pt',map_location='cpu',weights_only=False)
    model=CharacterCNN(len(saved['classes'])).to(device);model.load_state_dict(saved['model']);model.eval()
    with Image.open(args.image) as im:array=prepare_image(im)
    tensor=torch.from_numpy(array.copy()).to(device).float()[None,None]/255
    with torch.inference_mode():
        values,indices=model(tensor).softmax(1)[0].topk(5)
    result={'image':str(args.image.resolve()),'scope':'3755 trained classes only; single character on a light background','top5':[{'character':saved['classes'][i],'score':float(v)} for v,i in zip(values.cpu(),indices.cpu())]}
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
