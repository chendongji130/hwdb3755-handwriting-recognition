"""Stream all 3,755 GB2312 level-1 classes into memory-mappable arrays."""
from pathlib import Path
from contextlib import ExitStack
import zipfile,struct,json,hashlib,random,time,argparse,os
import numpy as np
from PIL import Image
from preprocessing import prepare_image

ROOT=Path(__file__).resolve().parent
ARCHIVES=['Gnt1.1TrainPart1.zip','Gnt1.1TrainPart2.zip','Gnt1.1Test.zip']
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(os.environ.get('HWDB_DATA_DIR',ROOT/'raw_data')))
    args=parser.parse_args()
    archives=[args.data_dir/p for p in ARCHIVES]
    missing=[str(p) for p in archives if not p.is_file()]
    if missing:parser.error('Missing official GNT archives: '+', '.join(missing))
    out=ROOT/'data';out.mkdir(exist_ok=True)
    examples=ROOT/'examples';examples.mkdir(exist_ok=True)
    classes=[bytes([a,b]).decode('gb2312') for a in range(0xb0,0xd8) for b in range(0xa1,0xff) if (a,b)<=(0xd7,0xf9)]
    assert len(classes)==3755
    mapping={char.encode('gb2312'):i for i,char in enumerate(classes)}
    (ROOT/'classes.json').write_text(json.dumps({'selection':'All 3755 GB2312 level-1 Chinese characters in GB-code order; alphanumeric and symbol samples excluded','characters':classes},ensure_ascii=False,indent=2),encoding='utf-8')
    writers={};entries=[]
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for name in sorted(n for n in z.namelist() if n.lower().endswith('.gnt')):
                writer=int(Path(name).stem.split('-')[0]);assert writer not in writers
                writers[writer]='test' if 'Test' in archive.name else 'train';entries.append((archive,name,writer))
    pool=sorted(w for w,s in writers.items() if s=='train');assert len(pool)==240
    for writer in random.Random(2026).sample(pool,24):writers[writer]='val'
    partitions={s:sorted(w for w,v in writers.items() if v==s) for s in ['train','val','test']}
    previous=json.loads((ROOT/'initial_data_audit.json').read_text(encoding='utf-8'))
    assert partitions==previous['writer_split'],'Pretraining and full training must use exactly the same writer splits.'
    counts={s:np.zeros(3755,dtype=np.int64) for s in partitions}
    metadata={s:{'labels':[],'writers':[],'sample_indices':[]} for s in partitions}
    begin=time.monotonic()
    with ExitStack() as stack:
        streams={s:stack.enter_context((out/f'{s}_images.bin').open('wb',buffering=8*1024*1024)) for s in partitions}
        for j,(archive,name,writer) in enumerate(entries):
            split=writers[writer];meta=metadata[split]
            with zipfile.ZipFile(archive) as z,z.open(name) as source:
                index=0
                while True:
                    header=source.read(10)
                    if not header:break
                    assert len(header)==10
                    size,tag,w,h=struct.unpack('<I2sHH',header)
                    assert size==10+w*h and w>0 and h>0
                    bitmap=source.read(size-10);assert len(bitmap)==size-10
                    if tag in mapping:
                        label=mapping[tag];image=Image.frombytes('L',(w,h),bitmap)
                        streams[split].write(prepare_image(image).tobytes())
                        meta['labels'].append(label);meta['writers'].append(writer);meta['sample_indices'].append(index);counts[split][label]+=1
                        if split=='test' and label in [0,500,1000,1500,2000,2500,3000,3754] and not (examples/f'class_{label:04d}.png').exists():
                            image.save(examples/f'class_{label:04d}.png')
                    index+=1
            if (j+1)%20==0:print(f'Prepared {j+1}/300 writers; {time.monotonic()-begin:.1f}s',flush=True)
    audit={'seed':2026,'classes':3755,'image_shape':[1,64,64],'preprocessing':'Shared preprocessing.py: fit within 56x56, center on white 64x64, invert, divide by 255 in model','writer_split':partitions,'same_writer_split_as_500_class_pretraining':True,'splits':{},'sources':[]}
    for split,meta in metadata.items():
        assert (counts[split]>0).all()
        assert (out/f'{split}_images.bin').stat().st_size==len(meta['labels'])*4096
        np.savez(out/f'{split}_metadata.npz',labels=np.array(meta['labels'],np.int64),writers=np.array(meta['writers'],np.int32),sample_indices=np.array(meta['sample_indices'],np.int32))
        audit['splits'][split]={'samples':len(meta['labels']),'writers':len(partitions[split]),'min_per_class':int(counts[split].min()),'max_per_class':int(counts[split].max())}
    for archive in archives:
        with archive.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        audit['sources'].append({'file':archive.name,'bytes':archive.stat().st_size,'sha256':sha})
    assert sum(v['samples'] for v in audit['splits'].values())==1121749
    assert audit['splits']['test']['samples']==223991
    (ROOT/'data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit['splits'],indent=2),flush=True)
if __name__=='__main__':main()
