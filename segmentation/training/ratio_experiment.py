"""Nested SCUT training fractions, equal optimizer budgets, cached frozen graphs."""
from collections import defaultdict,Counter
from pathlib import Path
import gzip,hashlib,json,math,os,time
import numpy as np
import torch
from torch import nn


def nested_trajectory_subsets(records,fractions,seed):
    assert sorted(fractions)==list(fractions) and all(0<f<=1 for f in fractions) and fractions[-1]==1
    by_class=defaultdict(list)
    for r in records:by_class[r['label']].append(r['fingerprint'])
    ranked={c:sorted(hashes,key=lambda h:hashlib.sha256(f'{seed}:{h}'.encode()).hexdigest()) for c,hashes in by_class.items()}
    subsets={}
    previous=set()
    for fraction in fractions:
        chosen={h for hashes in ranked.values() for h in hashes[:max(1,int(math.floor(len(hashes)*fraction))) ]}
        assert previous<=chosen
        subsets[fraction]=chosen;previous=chosen
    assert len(previous)==len(records),'Repeated trajectory in train pool'
    return subsets


def feature_mask_for_subset(trajectory_ids,subset):
    mask=np.asarray([h in subset for h in trajectory_ids],dtype=bool)
    assert mask.any() and set(h for h,keep in zip(trajectory_ids,mask) if keep)==subset
    return mask


def head_digest(head):
    h=hashlib.sha256()
    for name,value in sorted(head.state_dict().items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_ratio_head(CharacterCNN,base_saved,feature_audit,folder,subset,fraction,seed,config,device,out,source_version):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    classes=feature_audit['characters'];offset=len(base_saved['classes']);assert offset==3755
    new_classes=classes[offset:]
    with np.load(Path(folder)/'symbol_train.npz') as f:all_train={k:v.copy() for k,v in f.items()}
    train_ids=json.loads((Path(folder)/'symbol_train_trajectories.json').read_text(encoding='utf-8'))
    mask=feature_mask_for_subset(train_ids,subset)
    train={k:v[mask] for k,v in all_train.items() if k in ('features','old_lse','labels')}
    del all_train
    assert set(np.unique(train['labels']))==set(range(len(new_classes)))
    with np.load(Path(folder)/'symbol_val.npz') as f:val={k:v.copy() for k,v in f.items()}
    with np.load(Path(folder)/'han_train.npz') as f:replay={k:v.copy() for k,v in f.items() if k in ('features','old_lse')}
    with np.load(Path(folder)/'han_val.npz') as f:hanval={k:v.copy() for k,v in f.items()}
    torch.manual_seed(seed)
    head=nn.Linear(512,len(new_classes)).to(device)
    initial_sha=head_digest(head)
    optimizer=torch.optim.AdamW(head.parameters(),lr=config['lr'],weight_decay=1e-4)
    rounds=config['rounds'];updates_per_round=config['updates_per_round'];total_updates=rounds*updates_per_round
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total_updates,eta_min=1e-5)
    contract={'feature_signature':feature_audit['signature'],'subset_sha256':signed(sorted(subset)),
              'fraction':fraction,'seed':seed,'initial_head_sha256':initial_sha,'config':config,'source_version':source_version,
              'selected_trajectories':len(subset),'selected_rendered_rows':len(train['features']),
              'total_optimizer_updates':total_updates,'classes':classes,
              'sampling':'uniform WITH replacement from selected rendered rows; fixed independent Han replay stream',
              'checkpoint_selection':'same SCUT validation + tuning Han-proxy rule as 04h; no line CER in checkpoint selection',
              'torch':str(torch.__version__),'device':str(device),'numpy':np.__version__}
    signature=signed(contract);receipt=out/'training_contract.json'
    if receipt.exists():assert json.loads(receipt.read_text(encoding='utf-8'))['signature']==signature,'Training contract changed; new output folder required'
    else:write_json_file(receipt,{'signature':signature,'contract':contract})
    arrays={k:torch.tensor(v,device=device) for k,v in train.items()}
    replay_t={k:torch.tensor(v,device=device) for k,v in replay.items()}
    symbol_rng=torch.Generator().manual_seed(seed+100000)
    replay_rng=torch.Generator().manual_seed(seed+200000)
    history=[];best_key=None;start=1;updates_done=0
    if (out/'last.pt').exists():
        cp=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert cp['signature']==signature
        head.load_state_dict(cp['head']);optimizer.load_state_dict(cp['optimizer']);scheduler.load_state_dict(cp['scheduler'])
        history,best_key,start,updates_done=cp['history'],tuple(cp['best_key']),cp['round']+1,cp['updates_done']
        symbol_rng.set_state(cp['symbol_rng']);replay_rng.set_state(cp['replay_rng'])
        print(f'Resume fraction={fraction:.0%}, seed={seed}, after round {start-1}',flush=True)
    for round_index in range(start,rounds+1):
        began=time.perf_counter();head.train();running=0
        for step in range(updates_per_round):
            ii=torch.randint(len(train['features']),(config['batch_size'],),generator=symbol_rng).to(device)
            jj=torch.randint(len(replay['features']),(config['batch_size'],),generator=replay_rng).to(device)
            logits=head(arrays['features'][ii]);old=arrays['old_lse'][ii]
            ce=(torch.logaddexp(old,logits.logsumexp(1))-logits.gather(1,arrays['labels'][ii,None]).squeeze(1)).mean()
            negatives=head(replay_t['features'][jj]);old_neg=replay_t['old_lse'][jj]
            penalty=(torch.logaddexp(old_neg,negatives.logsumexp(1))-old_neg).mean()
            loss=ce+config['replay_weight']*penalty;assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5)
            optimizer.step();scheduler.step();updates_done+=1;running+=float(loss.detach())
        measured=evaluate_new_head(head,val,hanval,None,None,new_classes,device)
        intrusion=measured['han_proxy_new_class_intrusion_rate'];accuracy=measured['group_balanced_accuracy']
        feasible=intrusion<=config['maximum_proxy_intrusion']
        key=(int(feasible),accuracy if feasible else -intrusion,accuracy)
        row={'round':round_index,'optimizer_updates':updates_done,'train_loss':running/updates_per_round,
             'val_accuracy':measured['accuracy'],'val_group_balanced_accuracy':accuracy,
             'han_proxy_intrusion':intrusion,'seconds':time.perf_counter()-began}
        history.append(row)
        if best_key is None or key>best_key:
            best_key=key
            state={k:v.detach().cpu().clone() for k,v in base_saved['model'].items()}
            state['classifier.5.weight']=torch.cat([state['classifier.5.weight'],head.weight.detach().cpu()])
            state['classifier.5.bias']=torch.cat([state['classifier.5.bias'],head.bias.detach().cpu()])
            atomic_torch_save({'model':state,'classes':classes,'round':round_index,'signature':signature,'metrics':measured,
                              'contract':contract,'initial_head_sha256':initial_sha},out/'best.pt')
            write_json_file(out/'selected_validation.json',measured)
        atomic_torch_save({'head':head.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'history':history,'best_key':best_key,'round':round_index,'updates_done':updates_done,'signature':signature,
            'symbol_rng':symbol_rng.get_state(),'replay_rng':replay_rng.get_state()},out/'last.pt')
        write_json_file(out/'history.json',history)
        if round_index%5==0 or round_index==rounds:
            print(f'{fraction:.0%} seed={seed} round={round_index}/{rounds}; symbol validation={accuracy:.2%}; proxy intrusion={intrusion:.2%}',flush=True)
    assert updates_done==total_updates
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True);assert selected['signature']==signature
    for name,value in base_saved['model'].items():
        actual=selected['model'][name][:offset] if name in ('classifier.5.weight','classifier.5.bias') else selected['model'][name]
        assert torch.equal(value,actual),name
    write_json_file(out/'completion.json',{'signature':signature,'complete':True,'optimizer_updates':updates_done,
        'initial_head_sha256':initial_sha,'fraction':fraction,'seed':seed,'selected_round':selected['round']})
    return selected,history


def cached_joint_top5(features,old_lse,old_values,old_ids,new_weight,new_bias,classes,device):
    """Exact joint softmax using old top5/logZ and added head; no old logits dropped from denominator."""
    predictions=[];offset=len(classes)-len(new_bias) if new_bias is not None else len(classes)
    with torch.inference_mode():
        for start in range(0,len(features),512):
            end=start+512
            old_v=torch.tensor(old_values[start:end],device=device)
            old_i=torch.tensor(old_ids[start:end],device=device,dtype=torch.long)
            lse=torch.tensor(old_lse[start:end],device=device)
            if new_bias is None:
                values,ids=old_v,old_i
            else:
                h=torch.tensor(features[start:end],device=device)
                logits=nn.functional.linear(h,new_weight,new_bias)
                new_v,new_i=logits.topk(min(5,logits.shape[1]),dim=1)
                candidates=torch.cat([old_v,new_v],1);candidate_ids=torch.cat([old_i,new_i+offset],1)
                values,where=candidates.topk(5,dim=1);ids=candidate_ids.gather(1,where)
                lse=torch.logaddexp(lse,logits.logsumexp(1))
            probs=(values-lse[:,None]).exp()
            for indices,scores in zip(ids.cpu().tolist(),probs.cpu().tolist()):
                predictions.append({'character':classes[indices[0]],'score':scores[0],
                                    'top5':[classes[i] for i in indices],'top5_scores':scores})
    return predictions
