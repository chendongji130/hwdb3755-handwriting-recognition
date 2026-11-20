"""Audit split isolation and raw-image reproducibility; smoke-test saved inference."""
from pathlib import Path
import json,hashlib
import numpy as np
import joblib
from PIL import Image
from preprocessing import prepare_image
from features import FeatureExtractor

ROOT=Path(__file__).resolve().parent
def main():
    records=[json.loads(s) for s in (ROOT/'data/samples.jsonl').read_text(encoding='utf-8').splitlines()]
    expected=np.load(ROOT/'data/images.npy');audit=json.loads((ROOT/'data_audit.json').read_text(encoding='utf-8'))
    for i,row in enumerate(records):
        with Image.open(ROOT/row['crop_file']) as im:actual=prepare_image(im)
        assert np.array_equal(actual,expected[i]),row['id']
    bysplit={s:[r for r in records if r['split']==s] for s in ['train','val','test']}
    groups={s:{r['group'] for r in rs} for s,rs in bysplit.items()}
    for a,b in [('train','val'),('train','test'),('val','test')]:assert not groups[a]&groups[b]
    for s,rs in bysplit.items():
        for label in [0,1]:assert {r['character'] for r in rs if r['label']==label}==set('我成学家道')
    # Independent raw preprocessing followed by serialization reload and one-image forward calls.
    predictions=[json.loads(s) for s in (ROOT/'results/predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    cases=[r for r in predictions if r['split']=='test']
    artifact=joblib.load(ROOT/'models/writer_head.joblib');extractor=FeatureExtractor(ROOT/'models/character_encoder.pt')
    deltas=[]
    for row in cases:
        with Image.open(ROOT/row['crop_file']) as im:pixel=prepare_image(im)
        score=float(artifact['pipeline'].predict_proba(extractor.transform(pixel[None]))[0,1])
        deltas.append(abs(score-row['target_score']))
        # cuDNN may select different convolution kernels for single versus batch inference.
        # Require all decisions to agree and scores to differ by under one thousandth.
        assert abs(score-row['target_score'])<1e-3 and (score>=.5)==bool(row['predicted'])
    with (ROOT/'models/character_encoder.pt').open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==audit['pretrained_encoder_sha256']
    result={'raw_image_preprocessing_reproduced':len(records),'group_isolation_passed':True,'all_five_characters_present_in_every_label_split':True,'saved_model_inference_cases':len(cases),'all_single_image_decisions_match_batch_test':True,'max_score_delta':max(deltas),'score_tolerance':.001,'encoder_unchanged':True}
    (ROOT/'results/verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
