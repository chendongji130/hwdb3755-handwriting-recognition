"""SCUT POT adapter and a frozen-feature unified classifier, without GNT inputs."""
from collections import Counter, defaultdict
from pathlib import Path
import contextlib,csv,gzip,hashlib,json,math,os,platform,struct,time,unicodedata,zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
import torch
from torch import nn


def digest_file(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def signed(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def write_json_file(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temporary,path)


def atomic_torch_save(value,path):
    temporary=Path(path).with_suffix('.tmp');torch.save(value,temporary);os.replace(temporary,path)


def char_group(c):
    if 0x3400<=ord(c)<=0x9fff or 0x20000<=ord(c)<=0x323af: return 'Han'
    category=unicodedata.category(c)
    if category=='Nd': return 'digit'
    if category.startswith('P'): return 'punctuation'
    if 'LATIN' in unicodedata.name(c,'') or 'A'<=c<='Z' or 'a'<=c<='z': return 'Latin'
    return 'other'


def locate_scut(input_root,configured):
    path=Path(configured) if configured else None
    if path and path.exists():
        if path.is_file():
            assert path.suffix.lower()=='.zip';return path
        if path.name in ('label','pot'): path=path.parent
        assert (path/'label').is_dir() and (path/'pot').is_dir(), f'缺少同级 label/pot 目录：{path}'
        return path
    roots=sorted({p.parent for p in Path(input_root).rglob('pot') if p.is_dir() and (p.parent/'label').is_dir()
                  and list(p.glob('onHCCTestDB-SymbolChar*.pot'))})
    archives=sorted(p for p in Path(input_root).rglob('*.zip') if 'symbolchar' in p.name.lower())
    choices=roots if roots else archives
    assert len(choices)==1, f'无法唯一定位 SCUT；请设置 SCUT_ROOT 为含 label 和 pot 的父目录。候选：{choices}'
    return choices[0]


def load_scut(path):
    """Count every record, validate labels/strokes, then deduplicate globally."""
    path=Path(path);receipts=[];unique={};labels=Counter();perfile=[];tag_labels=defaultdict(set)
    with contextlib.ExitStack() as stack:
        if path.is_file():
            z=stack.enter_context(zipfile.ZipFile(path));assert z.testzip() is None
            names=sorted(n for n in z.namelist() if n.endswith('.pot'))
            reader=z.read
        else:
            names=sorted('pot/'+p.name for p in (path/'pot').glob('*.pot'))
            reader=lambda name:(path/name).read_bytes()
        assert len(names)==5, 'Expected the five SymbolChar POT files'
        for name in names:
            label_name=name.replace('/pot/','/label/')[:-4]+'.txt' if '/pot/' in name else name.replace('pot/','label/',1)[:-4]+'.txt'
            raw,label_bytes=reader(name),reader(label_name)
            receipts.extend([{'file':'pot/'+Path(name).name,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)},
                             {'file':'label/'+Path(label_name).name,'sha256':hashlib.sha256(label_bytes).hexdigest(),'bytes':len(label_bytes)}])
            text_labels=label_bytes.decode('utf-8-sig').splitlines();pos=index=0
            while pos<len(raw):
                size,tag,nst=struct.unpack_from('<HIH',raw,pos)
                assert size>=12 and pos+size<=len(raw) and (size-8)%4==0
                points=list(struct.iter_unpack('<hh',raw[pos+8:pos+size]));assert points[-1]==(-1,-1)
                strokes=[];current=[]
                for x,y in points:
                    if x==-1:
                        assert y in (0,-1), 'Unexpected pen-up marker'
                        if current: strokes.append(current);current=[]
                    else:
                        assert x>=0 and y>=0;current.append((x,y))
                assert not current and len(strokes)==nst and strokes
                assert index<len(text_labels) and len(text_labels[index])==1
                c=text_labels[index];assert c.isprintable() and not c.isspace() and c!='\ufffd'
                fingerprint=signed(strokes)
                if fingerprint in unique: assert unique[fingerprint]['label']==c, 'Conflicting identical-trajectory labels'
                else: unique[fingerprint]={'label':c,'strokes':strokes,'fingerprint':fingerprint,'file':name,'record_index':index}
                labels[c]+=1;tag_labels[tag].add(c);index+=1;pos+=size
            assert index==len(text_labels);perfile.append({'file':name,'records':index})
    assert all(len(cs)==1 for cs in tag_labels.values()), 'POT tags map to conflicting UTF-8 labels'
    counts=Counter(r['label'] for r in unique.values())
    assert sum(labels.values())==50000 and len(unique)==18992 and len(counts)==195, 'Unexpected dataset version; inspect audit before changing expectations'
    audit={'records':sum(labels.values()),'classes':len(counts),'unique_trajectories':len(unique),
           'exact_duplicates':sum(labels.values())-len(unique),'unique_per_class':dict(sorted(counts.items())),
           'files':perfile,'source_receipts':sorted(receipts,key=lambda r:r['file']),
           'near_duplicate_check':'not performed','writer_independence':'not established',
           'source':'https://github.com/HCIILAB/IME_Test/tree/master/SCUT-onHCCTestDB'}
    return list(unique.values()),audit


def split_scut(records,smoke=False):
    by_class=defaultdict(list)
    for r in records: by_class[r['label']].append(r)
    train,val=[],[]
    for c,rs in sorted(by_class.items()):
        rs=sorted(rs,key=lambda r:r['fingerprint']);assert len(rs)>=2
        count=max(1,int(round(len(rs)*.10)))
        val.extend(rs[:1] if smoke else rs[:count]);train.extend(rs[count:count+1] if smoke else rs[count:])
    assert not {r['fingerprint'] for r in train}&{r['fingerprint'] for r in val}
    assert {r['label'] for r in train}=={r['label'] for r in val}
    return train,val


RENDER_CONFIG={'seed':2026,'train_variants':3,'nominal_height_range':[56,96],
               'pen_width_ratio_range':[.022,.045],'rotation_degrees':5,'blur_probability':.35,
               'size_policy':'label-conditioned engineered ranges, not recovered physical scan sizes',
               'normalization':'none; ASCII/fullwidth and similar-looking labels remain distinct'}


def render_scut(record,variant=0):
    seed=int(record['fingerprint'][:16],16)^RENDER_CONFIG['seed']^(variant*104729)
    rng=np.random.default_rng(seed);c=record['label']
    nominal=float(rng.uniform(*RENDER_CONFIG['nominal_height_range']))
    maxw,maxh=.95*nominal,.95*nominal
    if c in '.。': maxw,maxh=.24*nominal,.24*nominal
    elif c in ',、': maxw,maxh=.28*nominal,.35*nominal
    elif c in ':;：；': maxw,maxh=.30*nominal,.65*nominal
    elif c in '‘’“”＇"': maxw,maxh=.42*nominal,.48*nominal
    elif c=='…': maxw,maxh=nominal,.18*nominal
    elif c in '-—_￣': maxw,maxh=.95*nominal,.18*nominal
    points=[xy for stroke in record['strokes'] for xy in stroke]
    xmin,xmax=min(p[0] for p in points),max(p[0] for p in points)
    ymin,ymax=min(p[1] for p in points),max(p[1] for p in points)
    scale=min(maxw/max(1,xmax-xmin),maxh/max(1,ymax-ymin))*float(rng.uniform(.85,1.10))
    factor=3;canvas=Image.new('L',(384,384),255);draw=ImageDraw.Draw(canvas)
    pen=max(3,int(round(nominal*rng.uniform(*RENDER_CONFIG['pen_width_ratio_range'])*factor)))
    for stroke in record['strokes']:
        xy=[((x-(xmin+xmax)/2)*scale*factor+192,(y-(ymin+ymax)/2)*scale*factor+192) for x,y in stroke]
        if len(set(xy))==1:
            x,y=xy[0];draw.ellipse((x-pen/2,y-pen/2,x+pen/2,y+pen/2),fill=0)
        else: draw.line(xy,fill=0,width=pen,joint='curve')
    canvas=canvas.rotate(float(rng.uniform(-5,5)),resample=Image.Resampling.BICUBIC,fillcolor=255)
    canvas=canvas.resize((128,128),Image.Resampling.LANCZOS)
    if rng.random()<RENDER_CONFIG['blur_probability']: canvas=canvas.filter(ImageFilter.GaussianBlur(float(rng.uniform(.15,.45))))
    mask=np.asarray(canvas)<220;y,x=np.nonzero(mask);assert len(x)
    # Tight crop + 2px, followed by the ORIGINAL non-enlarging prepare_image.
    return canvas.crop((max(0,int(x.min())-2),max(0,int(y.min())-2),min(128,int(x.max())+3),min(128,int(y.max())+3)))


@torch.inference_mode()
def frozen_features(model,images,prepare_image,device,batch=128):
    model.eval();features=[];lses=[];maxima=[];top1=[];scores=[]
    for start in range(0,len(images),batch):
        arrays=np.stack([prepare_image(im) for im in images[start:start+batch]])
        x=torch.from_numpy(arrays.copy()).unsqueeze(1).float().div_(255).to(device)
        h=model.classifier[:-1](model.features(x));logits=model.classifier[-1](h).float()
        lse=logits.logsumexp(1);maximum,ids=logits.max(1)
        features.append(h.float().cpu().numpy());lses.append(lse.cpu().numpy())
        maxima.append(maximum.cpu().numpy());top1.append(ids.cpu().numpy());scores.append((maximum-lse).exp().cpu().numpy())
    assert features
    return {'features':np.concatenate(features),'old_lse':np.concatenate(lses),'old_max':np.concatenate(maxima),
            'old_top1':np.concatenate(top1),'old_confidence':np.concatenate(scores)}


def mine_han_features(rows,allowed_writers,limit,reader,model,prepare_image,device,scale_estimator,segmenter,confidence=.98):
    by_writer=defaultdict(list)
    for row in rows:
        assert row['writer'] in allowed_writers
        by_writer[row['writer']].append(row)
    quota=max(1,math.ceil(limit/len(by_writer)));pieces=[];metadata=[]
    for number,writer in enumerate(sorted(by_writer)):
        images=[];provenance=[]
        for row in sorted(by_writer[writer],key=lambda r:r['id'])[:16]:
            image=reader(row).image();scale=scale_estimator(image)
            if scale.get('blank'):continue
            h=float(scale.get('primary_glyph_height',scale.get('legacy_glyph_height',image.height)))
            boxes,crops,_=segmenter(image)
            for box,crop in zip(boxes,crops):
                a=np.asarray(crop)<200;yy,xx=np.nonzero(a)
                if len(xx)<32:continue
                width,height=int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)
                if .40<=width/max(h,1)<=1.50 and .60<=height/max(h,1)<=1.40:
                    images.append(crop);provenance.append({'id':row['id'],'writer':writer,'source':row['source'],'box':list(box)})
            if len(images)>=quota*4:break
        if images:
            extracted=frozen_features(model,images,prepare_image,device)
            keep=np.flatnonzero(extracted['old_confidence']>=confidence)[:quota]
            if len(keep):
                pieces.append({k:v[keep] for k,v in extracted.items()})
                metadata.extend([{**provenance[k],'teacher_top1':int(extracted['old_top1'][k]),
                                  'teacher_confidence':float(extracted['old_confidence'][k])} for k in keep])
        if (number+1)%24==0:print('Han proxy mining writers:',number+1,'/',len(by_writer),flush=True)
        if len(metadata)>=limit:break
    assert pieces,'未找到足够的高置信汉字候选；没有放宽条件或使用文本真值兜底。'
    result={k:np.concatenate([p[k] for p in pieces])[:limit] for k in pieces[0]}
    result['metadata']=metadata[:limit]
    assert len(result['features'])>=min(limit,8),'Han proxy set too small'
    return result


def make_feature_cache(train,val,base_classes,model,prepare_image,device,han_train,han_val,out,contract,smoke=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);signature=signed(contract)
    receipt=out/'feature_audit.json'
    if receipt.exists():
        audit=json.loads(receipt.read_text(encoding='utf-8'));assert audit['signature']==signature,'Changed feature inputs; use a new output directory'
        for name,sha in audit['sha256'].items(): assert digest_file(out/name)==sha,'Feature cache corruption'
        return audit
    new_classes=sorted({r['label'] for r in train}-set(base_classes),key=ord)
    assert new_classes and not set(new_classes)&set(base_classes)
    classes=list(base_classes)+new_classes;mapping={c:i for i,c in enumerate(new_classes)}
    for split,records in [('train',train),('val',val)]:
        chunks=[];labels=[];hashes=[]
        variants=[0] if split=='val' or smoke else list(range(1,1+RENDER_CONFIG['train_variants']))
        pending=[]
        for index,r in enumerate(records):
            if r['label'] not in mapping:continue
            for variant in variants:
                pending.append(render_scut(r,variant));labels.append(mapping[r['label']]);hashes.append(r['fingerprint'])
                if len(pending)>=256:
                    chunks.append(frozen_features(model,pending,prepare_image,device));pending=[]
            if (index+1)%2000==0:print('SCUT feature cache',split,index+1,'/',len(records),flush=True)
        if pending:chunks.append(frozen_features(model,pending,prepare_image,device))
        values={k:np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
        np.savez(out/f'symbol_{split}.npz',**values,labels=np.asarray(labels,np.int64))
        write_json_file(out/f'symbol_{split}_trajectories.json',hashes)
    for split,func in [('train',han_train),('val',han_val)]:
        values=func();write_json_file(out/f'han_{split}_proxy.json',values.pop('metadata'))
        np.savez(out/f'han_{split}.npz',**values)
    names=[p.name for p in out.iterdir() if p.suffix in ('.npz','.json')]
    audit={'signature':signature,'contract':contract,'characters':classes,'new_classes':len(new_classes),
           'class_groups':dict(Counter(map(char_group,new_classes))),
           'samples':{name:int(len(np.load(out/name)['features'])) for name in names if name.endswith('.npz')},
           'sha256':{name:digest_file(out/name) for name in names},
           'Han_proxy_note':'Image geometry and old-model confidence only; no character GT labels, not Han accuracy.'}
    write_json_file(receipt,audit);return audit


@torch.inference_mode()
def evaluate_new_head(head,data,han,old_weight,old_bias,new_classes,device):
    head.eval();support=np.zeros(len(new_classes),np.int64);correct=support.copy();intrusion=0
    for start in range(0,len(data['features']),512):
        h=torch.tensor(data['features'][start:start+512],device=device)
        labels=torch.tensor(data['labels'][start:start+512],device=device)
        new=head(h);oldmax=torch.tensor(data['old_max'][start:start+512],device=device)
        prediction=new.argmax(1);maximum=new.max(1).values
        ok=(prediction==labels)&(maximum>oldmax)
        yy=labels.cpu().numpy();support+=np.bincount(yy,minlength=len(new_classes))
        correct+=np.bincount(yy[ok.cpu().numpy()],minlength=len(new_classes))
    for start in range(0,len(han['features']),512):
        h=torch.tensor(han['features'][start:start+512],device=device)
        oldmax=torch.tensor(han['old_max'][start:start+512],device=device)
        intrusion+=int((head(h).max(1).values>oldmax).sum())
    groups={}
    for group in sorted(set(map(char_group,new_classes))):
        ii=[i for i,c in enumerate(new_classes) if char_group(c)==group];n=int(support[ii].sum())
        groups[group]={'samples':n,'accuracy':float(correct[ii].sum()/n) if n else None}
    return {'samples':int(support.sum()),'accuracy':float(correct.sum()/support.sum()),
            'group_balanced_accuracy':float(np.mean([v['accuracy'] for v in groups.values() if v['samples']])),
            'groups':groups,'han_proxy_samples':len(han['features']),'han_proxy_new_class_intrusion_rate':intrusion/len(han['features']),
            'han_proxy_old_top1_retained_rate':1-intrusion/len(han['features']),
            'per_class_support':support.tolist(),'per_class_correct':correct.tolist()}


def train_scut_head(CharacterCNN,base_saved,audit,folder,config,device,out,source_version):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.manual_seed(config['seed'])
    classes=audit['characters'];offset=len(base_saved['classes']);new_classes=classes[offset:]
    train={k:v.copy() for k,v in np.load(Path(folder)/'symbol_train.npz').items()}
    val=dict(np.load(Path(folder)/'symbol_val.npz'))
    replay={k:v.copy() for k,v in np.load(Path(folder)/'han_train.npz').items()}
    hanval=dict(np.load(Path(folder)/'han_val.npz'))
    head=nn.Linear(512,len(new_classes)).to(device)
    old_w=base_saved['model']['classifier.5.weight'];old_b=base_saved['model']['classifier.5.bias']
    optimizer=torch.optim.AdamW(head.parameters(),lr=config['lr'],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-5)
    contract={'config':config,'feature_signature':audit['signature'],'classes':classes,'source_version':source_version,
              'torch':str(torch.__version__),'device':str(device),'numpy':np.__version__,'python':platform.python_version(),
              'training':'only added output rows; frozen original feature extractor and all original output rows',
              'selection':'prefer Han-proxy intrusion <= threshold, then symbol validation group accuracy; otherwise minimum intrusion'}
    signature=signed(contract);contract_file=out/'training_contract.json'
    if contract_file.exists():assert json.loads(contract_file.read_text(encoding='utf-8'))['signature']==signature,'Changed training contract; new directory required'
    else:write_json_file(contract_file,{'signature':signature,'contract':contract})
    arrays={k:torch.tensor(v,device=device) for k,v in train.items() if k in ('features','old_lse','labels')}
    replay_t={k:torch.tensor(v,device=device) for k,v in replay.items() if k in ('features','old_lse')}
    generator=torch.Generator().manual_seed(config['seed']);history=[];best_key=None;bad=0;start=1
    if (out/'last.pt').exists():
        cp=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert cp['signature']==signature
        head.load_state_dict(cp['head']);optimizer.load_state_dict(cp['optimizer']);scheduler.load_state_dict(cp['scheduler'])
        history,best_key,bad,start=cp['history'],tuple(cp['best_key']),cp['bad'],cp['epoch']+1
        generator.set_state(cp['generator_rng']);print('Resume added-row training after epoch',start-1,flush=True)
    for epoch in range(start,config['epochs']+1):
        if history and bad>=config['patience'] and history[-1]['epoch']>=config['minimum_epochs']:break
        began=time.perf_counter();head.train();loss_sum=seen=0
        order=torch.randperm(len(train['features']),generator=generator)
        replay_order=torch.randint(len(replay['features']),(len(order),),generator=generator)
        for step in range(0,len(order),config['batch_size']):
            ii=order[step:step+config['batch_size']].to(device);jj=replay_order[step:step+config['batch_size']].to(device)
            new=head(arrays['features'][ii]);old_lse=arrays['old_lse'][ii]
            ce=(torch.logaddexp(old_lse,new.logsumexp(1))-new.gather(1,arrays['labels'][ii,None]).squeeze(1)).mean()
            han_new=head(replay_t['features'][jj]);han_old=replay_t['old_lse'][jj]
            mass_loss=(torch.logaddexp(han_old,han_new.logsumexp(1))-han_old).mean()
            loss=ce+config['replay_weight']*mass_loss;assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5);optimizer.step()
            loss_sum+=float(loss.detach())*len(ii);seen+=len(ii)
        measured=evaluate_new_head(head,val,hanval,old_w,old_b,new_classes,device)
        intrusion=measured['han_proxy_new_class_intrusion_rate'];score=measured['group_balanced_accuracy']
        feasible=intrusion<=config['maximum_proxy_intrusion']
        key=(int(feasible),score if feasible else -intrusion,score)
        row={'epoch':epoch,'train_loss':loss_sum/seen,'val_accuracy':measured['accuracy'],'val_group_balanced_accuracy':score,
             'han_proxy_intrusion':intrusion,'seconds':time.perf_counter()-began};history.append(row);scheduler.step()
        if best_key is None or key>best_key:
            best_key,bad=key,0
            state={k:v.detach().cpu().clone() for k,v in base_saved['model'].items()}
            state['classifier.5.weight']=torch.cat([old_w,head.weight.detach().cpu()])
            state['classifier.5.bias']=torch.cat([old_b,head.bias.detach().cpu()])
            atomic_torch_save({'model':state,'classes':classes,'epoch':epoch,'signature':signature,'metrics':measured,'contract':contract},out/'best.pt')
            write_json_file(out/'selected_validation.json',measured)
        else:bad+=1
        atomic_torch_save({'head':head.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'history':history,'best_key':best_key,'bad':bad,'epoch':epoch,'signature':signature,'generator_rng':generator.get_state()},out/'last.pt')
        write_json_file(out/'history.json',history)
        print(f'Epoch {epoch}: SCUT symbol validation {score:.2%}; Han-proxy intrusion {intrusion:.2%}',flush=True)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=False);assert selected['signature']==signature
    for key,value in base_saved['model'].items():
        actual=selected['model'][key][:offset] if key in ('classifier.5.weight','classifier.5.bias') else selected['model'][key]
        assert torch.equal(value,actual),f'Original CNN tensor changed: {key}'
    result=CharacterCNN(len(classes));result.load_state_dict(selected['model']);result=result.to(device).eval()
    return result,selected,history
