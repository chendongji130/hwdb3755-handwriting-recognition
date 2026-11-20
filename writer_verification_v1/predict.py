"""Classify one of five isolated character images as target_A or another writer."""
from pathlib import Path
import argparse,json,hashlib
import joblib
from PIL import Image
from features import FeatureExtractor
from preprocessing import prepare_image

ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path,help='Single dark-on-light character image')
    parser.add_argument('--character',required=True,choices=list('我成学家道'),help='Known written character; supplied by user, not inferred')
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args();artifact=joblib.load(ROOT/'models/writer_head.joblib');config=artifact['config']
    with (ROOT/'models/character_encoder.pt').open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==config['encoder_sha256']
    with Image.open(args.image) as image:array=prepare_image(image)
    features=FeatureExtractor(ROOT/'models/character_encoder.pt','cpu' if args.cpu else None).transform(array[None])
    score=float(artifact['pipeline'].predict_proba(features)[0,1])
    print(json.dumps({'image':str(args.image.resolve()),'declared_character':args.character,
        'predicted':'target_A' if score>=config['threshold'] else 'other_writer','target_score':score,
        'threshold':config['threshold'],'score_is_calibrated_probability':False,
        'scope':'Pilot for five specified characters; limited target-page testing; same-device other-writer testing remains unavailable'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
