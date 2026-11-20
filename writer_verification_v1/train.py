"""Train a regularized binary head; select using validation only, then open the test set."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
os.environ.setdefault('OMP_NUM_THREADS','8')
from pathlib import Path
import json,hashlib,time,platform
import numpy as np
import torch,sklearn,joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,roc_auc_score,log_loss,f1_score
from features import FeatureExtractor
from preprocessing import augment_image

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def measure(y,scores):
    predicted=(scores>=.5).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,predicted,labels=[0,1]).ravel())
    return {'samples':len(y),'target_samples':int(sum(y==1)),'other_samples':int(sum(y==0)),
        'accuracy':float(accuracy_score(y,predicted)),'balanced_accuracy':float(balanced_accuracy_score(y,predicted)),
        'target_recall':tp/(tp+fn),'other_rejection_rate':tn/(tn+fp),'false_accept_rate':fp/(fp+tn),
        'false_reject_rate':fn/(fn+tp),'target_precision':tp/(tp+fp) if tp+fp else 0,
        'macro_f1':float(f1_score(y,predicted,average='macro')),'roc_auc':float(roc_auc_score(y,scores)),
        'log_loss':float(log_loss(y,scores,labels=[0,1])),
        'confusion_matrix_true_rows_predicted_columns_other_target':[[tn,fp],[fn,tp]]}

def main():
    started=time.perf_counter();audit=read(ROOT/'data_audit.json')
    review=read(ROOT/'results/segmentation_audit.json')
    assert review['review_status']=='passed_visual_review', 'Inspect target crops before training'
    assert sha(ROOT/'data/samples.jsonl')==audit['samples_sha256']
    assert sha(ROOT/'data/images.npy')==audit['pixels_sha256']
    assert sha(ROOT/'models/character_encoder.pt')==audit['pretrained_encoder_sha256']
    records=[json.loads(s) for s in (ROOT/'data/samples.jsonl').read_text(encoding='utf-8').splitlines()]
    images=np.load(ROOT/'data/images.npy');labels=np.array([r['label'] for r in records],dtype=np.int64)
    indices={s:np.array([i for i,r in enumerate(records) if r['split']==s]) for s in ['train','val','test']}
    train=indices['train'];val=indices['val'];test=indices['test']
    assert len(images)==len(records)==1599
    torch.manual_seed(20261120);np.random.seed(20261120)
    extractor=FeatureExtractor(ROOT/'models/character_encoder.pt')
    print(f'Frozen CNN loaded on {extractor.device}; training binary classifier head',flush=True)
    rng=np.random.default_rng(20261120)
    # Every source receives the same augmentation recipe; augmented images remain training-only.
    variants=[images[train]]+[np.stack([augment_image(im,rng) for im in images[train]]) for _ in range(4)]
    xtrain=extractor.transform(np.concatenate(variants));ytrain=np.tile(labels[train],5)
    xval=extractor.transform(images[val]);yval=labels[val]
    np.savez_compressed(ROOT/'data/train_val_features.npz',train_features=xtrain,train_labels=ytrain,val_features=xval,val_labels=yval)
    candidates=[];best=None;best_key=None;best_model=None
    for c in [.01,.1,1.,10.]:
        pipe=make_pipeline(StandardScaler(),LogisticRegression(C=c,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=20261120))
        pipe.fit(xtrain,ytrain);scores=pipe.predict_proba(xval)[:,1];metric=measure(yval,scores)
        row={'C':c,'validation':metric,'iterations':pipe[-1].n_iter_.tolist()};candidates.append(row)
        key=(metric['balanced_accuracy'],-metric['log_loss'],-c)
        if best_key is None or key>best_key:best_key=key;best=row;best_model=pipe
        print(f'C={c:g}: val balanced accuracy {metric["balanced_accuracy"]:.4%}, target recall {metric["target_recall"]:.4%}, other rejection {metric["other_rejection_rate"]:.4%}',flush=True)
    config={'model':'Frozen pretrained 3755-class CharacterCNN encoder + standardized 512D features + binary logistic head',
        'fine_tuned_encoder':False,'classes':{'0':'other_writer','1':'target_A'},'characters':list('我成学家道'),
        'feature_dimension':512,'threshold':.5,'score_calibrated_on_independent_data':False,
        'seed':20261120,'regularization_candidates':[.01,.1,1.,10.],'selected_C':best['C'],
        'selection':'Validation balanced accuracy; tie break by validation log loss then smaller C; fixed threshold 0.5',
        'class_weight':'balanced','original_training_samples':len(train),'training_views_per_original':5,
        'training_views_total':len(xtrain),'augmentation':'Original + four independent rotations ±5 degrees, scale 0.94–1.06, shifts ±2 pixels; no flips',
        'positive_split':'Physical-row-grouped 60/20/20 from ONE PAGE; positive test is same-page exploratory only',
        'negative_split':'216/24/60 disjoint CASIA writers, matching character-CNN pretraining splits',
        'risk':'Writer label is confounded with image source; this run cannot establish reliability on other people scanned by the user',
        'encoder_sha256':sha(ROOT/'models/character_encoder.pt'),'manifest_sha256':sha(ROOT/'data/samples.jsonl'),
        'device':extractor.device,'gpu':torch.cuda.get_device_name(0) if extractor.device=='cuda' else None,
        'python':platform.python_version(),'torch':torch.__version__,'sklearn':sklearn.__version__}
    artifact={'pipeline':best_model,'config':config}
    joblib.dump(artifact,ROOT/'models/writer_head.joblib')
    write(ROOT/'results/selection.json',{'candidates':candidates,'selected':best,'test_used_for_selection':False,
        'model_sha256_before_test':sha(ROOT/'models/writer_head.joblib')})
    write(ROOT/'config.json',config)
    print('Selection frozen; evaluating held-out rows and CASIA test writers',flush=True)
    # Only now extract test features and evaluate the selected immutable classifier.
    selected=joblib.load(ROOT/'models/writer_head.joblib')['pipeline']
    xtest=extractor.transform(images[test]);test_scores=selected.predict_proba(xtest)[:,1]
    val_scores=selected.predict_proba(xval)[:,1]
    train_scores=selected.predict_proba(xtrain[:len(train)])[:,1]
    outputs={'train_original':measure(labels[train],train_scores),'validation':measure(labels[val],val_scores),
        'test':measure(labels[test],test_scores),'test_by_character':{}}
    for char in config['characters']:
        selected_char=np.array([records[i]['character']==char for i in test]);outputs['test_by_character'][char]=measure(labels[test][selected_char],test_scores[selected_char])
    output_rows=[]
    for split,ids,scores in [('train',train,train_scores),('val',val,val_scores),('test',test,test_scores)]:
        for i,score in zip(ids,scores):
            output_rows.append({**records[int(i)],'target_score':float(score),'predicted':int(score>=.5),'correct':bool((score>=.5)==labels[i])})
    (ROOT/'results/predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in output_rows),encoding='utf-8')
    outputs['elapsed_seconds']=time.perf_counter()-started
    outputs['selection_model_sha256']=sha(ROOT/'models/writer_head.joblib')
    assert outputs['selection_model_sha256']==read(ROOT/'results/selection.json')['model_sha256_before_test']
    write(ROOT/'results/metrics.json',outputs)
    write(ROOT/'results/training_status.json',{'status':'completed','model':'models/writer_head.joblib','test_evaluated_once':True,'training_seconds':outputs['elapsed_seconds']})
    print(json.dumps(outputs,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
