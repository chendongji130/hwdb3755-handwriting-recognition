"""Fine-tune the 500-class image model on all 3,755 classes, selecting on validation only."""
from pathlib import Path
import argparse,random,time,json,csv,platform,hashlib,os
import numpy as np
import torch
from torch import nn
from model import CharacterCNN,augment
from data_io import load_split

ROOT=Path(__file__).resolve().parent

def atomic_save(obj,path):
    temporary=path.with_suffix('.tmp');torch.save(obj,temporary);os.replace(temporary,path)

@torch.inference_mode()
def evaluate(model,x,y,collect=False,batch=512):
    model.eval();correct=0;loss=0;details={'predicted':[],'scores':[],'top5_indices':[],'top5_scores':[]}
    for start in range(0,len(y),batch):
        inputs=x[start:start+batch,None].float().div_(255).contiguous(memory_format=torch.channels_last)
        target=y[start:start+batch]
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(inputs)
        logits=logits.float();pred=logits.argmax(1)
        loss+=nn.functional.cross_entropy(logits,target,reduction='sum').item();correct+=(pred==target).sum().item()
        if collect:
            prob=logits.softmax(1);values,indices=prob.topk(5,dim=1)
            details['predicted'].append(pred.cpu().numpy());details['scores'].append(prob.gather(1,pred[:,None]).squeeze(1).cpu().numpy())
            details['top5_indices'].append(indices.cpu().numpy());details['top5_scores'].append(values.cpu().numpy())
    metrics={'accuracy':correct/len(y),'loss':loss/len(y)}
    return (metrics,{k:np.concatenate(v) for k,v in details.items()}) if collect else metrics

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=25);parser.add_argument('--batch-size',type=int,default=512);args=parser.parse_args()
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.cuda.manual_seed_all(2026);torch.set_num_threads(8)
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    for name in ['models','results','figures']:(ROOT/name).mkdir(exist_ok=True)
    classes=json.loads((ROOT/'classes.json').read_text(encoding='utf-8'))['characters'];assert len(classes)==3755
    model=CharacterCNN(3755).cuda().to(memory_format=torch.channels_last)
    initial=ROOT/'models/initial_500.pt';initial_sha=hashlib.sha256(initial.read_bytes()).hexdigest()
    config={'seed':2026,'classes':3755,'epochs':args.epochs,'batch_size':args.batch_size,'optimizer':'AdamW','learning_rate':.001,'weight_decay':.0001,'label_smoothing':.05,'scheduler':'CosineAnnealingLR','minimum_lr':.00002,'minimum_epochs':15,'early_stopping_patience':7,'parameters':sum(p.numel() for p in model.parameters()),'classification_head':'Linear 3072->512, LayerNorm, GELU, Dropout 0.3, Linear 512->3755','augmentation':'Rotation +/-8 degrees, affine scale 0.9-1.1, shifts +/-4% image size; no flips','input':'1x64x64 grayscale, dark ink becomes high values, /255','torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'python':platform.python_version(),'mixed_precision':'bfloat16 CUDA autocast for training and evaluation','memory_format':'channels_last','initialization':'All matching layers and first 500 output rows copied from the selected 500-class checkpoint; remaining output rows random; all layers trainable; optimizer and schedule reset','initial_checkpoint_sha256':initial_sha,'data_audit_sha256':hashlib.sha256((ROOT/'data_audit.json').read_bytes()).hexdigest(),'selection':'Best validation top-1 checkpoint; official test evaluated only after this training run completes','test_history':'The prior 500-class experiment already evaluated its 500-class subset of these official test writers. Those scores were not used to select parameters/checkpoints in this 3755-class run. Same writer splits used throughout.'}
    (ROOT/'results/config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    last=ROOT/'models/last.pt';best_file=ROOT/'models/best.pt'
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=config['minimum_lr'])
    history=[];best=-1;bad=0;start_epoch=1;elapsed=0
    if last.exists():
        saved=torch.load(last,map_location='cuda',weights_only=False)
        for key in ['epochs','batch_size','data_audit_sha256','initial_checkpoint_sha256']:assert saved['config'][key]==config[key],key
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        history=saved['history'];best=saved['best_accuracy'];bad=saved['bad_epochs'];start_epoch=saved['epoch']+1;elapsed=history[-1]['elapsed_seconds']
        torch.set_rng_state(saved['cpu_rng'].cpu());torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        print(f'Resuming after epoch {start_epoch-1}',flush=True)
    else:
        pretrained=torch.load(initial,map_location='cpu',weights_only=False);assert pretrained['classes']==classes[:500]
        state=model.state_dict();copied=[]
        for key,value in pretrained['model'].items():
            if state[key].shape==value.shape:state[key].copy_(value);copied.append(key)
            else:
                assert key in ['classifier.5.weight','classifier.5.bias'];state[key][:500].copy_(value)
        model.load_state_dict(state)
        (ROOT/'results/initialization.json').write_text(json.dumps({'source_sha256':initial_sha,'source_epoch':pretrained['epoch'],'fully_copied_tensors':copied,'copied_output_rows':500,'new_output_rows':3255,'same_writer_split':True},indent=2),encoding='utf-8')
        del pretrained,state
    print(json.dumps(config,indent=2),flush=True)
    print('Loading uint8 training/validation images to GPU',flush=True)
    train=load_split('train');val=load_split('val')
    x=torch.from_numpy(train['images']).cuda();y=torch.from_numpy(train['labels']).cuda()
    vx=torch.from_numpy(val['images']).cuda();vy=torch.from_numpy(val['labels']).cuda()
    del train,val
    criterion=nn.CrossEntropyLoss(label_smoothing=config['label_smoothing'])
    for epoch in range(start_epoch,args.epochs+1):
        began=time.monotonic();model.train();order=torch.randperm(len(y),device='cuda');loss_sum=0;correct=0;batches=0;lr=optimizer.param_groups[0]['lr']
        for indices in order.split(args.batch_size):
            inputs=augment(x[indices,None].float().div_(255)).contiguous(memory_format=torch.channels_last);target=y[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(inputs);loss=criterion(logits,target)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            loss_sum+=loss.item()*len(indices);correct+=(logits.argmax(1)==target).sum().item();batches+=1
            if batches%500==0:print(f'Epoch {epoch:02d} batch {batches}/{(len(y)+args.batch_size-1)//args.batch_size}',flush=True)
        measured=evaluate(model,vx,vy);torch.cuda.synchronize();seconds=time.monotonic()-began;elapsed+=seconds
        row={'epoch':epoch,'train_loss_smoothed':loss_sum/len(y),'train_accuracy_augmented':correct/len(y),'val_loss':measured['loss'],'val_accuracy':measured['accuracy'],'lr':lr,'seconds':seconds,'elapsed_seconds':elapsed,'batches':batches}
        history.append(row);scheduler.step()
        if measured['accuracy']>best:
            best=measured['accuracy'];bad=0
            atomic_save({'model':model.state_dict(),'epoch':epoch,'val_accuracy':best,'config':config,'classes':classes},best_file)
        else:bad+=1
        atomic_save({'model':model.state_dict(),'epoch':epoch,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'history':history,'best_accuracy':best,'bad_epochs':bad,'config':config,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},last)
        with (ROOT/'results/history.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerows(history)
        print(f"Epoch {epoch:02d}/{args.epochs}: train {row['train_accuracy_augmented']:.4%}, val {measured['accuracy']:.4%}, loss {measured['loss']:.4f}, {seconds:.1f}s; best {best:.4%}",flush=True)
        if epoch>=config['minimum_epochs'] and bad>=config['early_stopping_patience']:print('Validation early stopping',flush=True);break
    del x,y,vx,vy,optimizer;torch.cuda.empty_cache()
    selected=torch.load(best_file,map_location='cuda',weights_only=False);model.load_state_dict(selected['model'])
    test=load_split('test');tx=torch.from_numpy(test['images']).cuda();ty=torch.from_numpy(test['labels']).cuda()
    scores,details=evaluate(model,tx,ty,collect=True);true=test['labels'];pred=details['predicted']
    cm=np.zeros((3755,3755),dtype=np.int32);np.add.at(cm,(true,pred),1)
    tp=np.diag(cm).astype(float);support=cm.sum(1);pred_counts=cm.sum(0)
    f1=2*tp/np.maximum(support+pred_counts,1)
    metrics={'selected_epoch':selected['epoch'],'validation_accuracy':selected['val_accuracy'],'test_top1_accuracy':scores['accuracy'],'test_top5_accuracy':float((details['top5_indices']==true[:,None]).any(1).mean()),'test_macro_f1':float(f1.mean()),'test_cross_entropy':scores['loss'],'test_samples':len(true),'test_writers':len(np.unique(test['writers'])),'epochs_completed':len(history),'total_train_validation_seconds':elapsed,'best_checkpoint_sha256':hashlib.sha256(best_file.read_bytes()).hexdigest(),'test_policy':config['test_history']}
    np.savez(ROOT/'results/test_details.npz',true=true,**details)
    np.save(ROOT/'results/confusion_matrix.npy',cm)
    with (ROOT/'results/test_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['writer','sample_index','true_index','true_character','predicted_index','predicted_character','score','correct','top5'])
        for i in range(len(true)):writer.writerow([int(test['writers'][i]),int(test['sample_indices'][i]),int(true[i]),classes[true[i]],int(pred[i]),classes[pred[i]],float(details['scores'][i]),bool(pred[i]==true[i]),''.join(classes[j] for j in details['top5_indices'][i])])
    with (ROOT/'results/per_class_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['index','character','test_samples','correct','recall','f1'])
        for i in range(3755):writer.writerow([i,classes[i],int(support[i]),int(tp[i]),float(tp[i]/support[i]),float(f1[i])])
    (ROOT/'results/metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print('FINAL METRICS',json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
