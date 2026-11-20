"""Build a writer binary-classification pilot; never use OCR scores to select crops."""
from pathlib import Path
import hashlib,json,struct,zipfile,shutil,time,os,argparse
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from preprocessing import prepare_image

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('HWDB_TARGET_SHEET',str(ROOT/'raw_data/target_sheet.jpg')))
BASE=Path(os.environ.get('HWDB_BASE_DIR',str(ROOT.parent)))
GNT=Path(os.environ.get('HWDB_GNT_DIR',str(ROOT/'raw_data/hwdb_gnt')))
CHARS=list('我成学家道')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def runs(v):
    d=np.diff(np.r_[0,np.asarray(v,dtype=np.int16),0]);return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def main():
    for name in ['data','data/target_crops','data/other_crops','figures','models','results']:(ROOT/name).mkdir(parents=True,exist_ok=True)
    gray=np.array(Image.open(SOURCE).convert('L'))
    _,mask=cv2.threshold(gray,0,1,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    active=cv2.morphologyEx((mask.sum(1)>4).astype(np.uint8)[:,None],cv2.MORPH_CLOSE,np.ones((25,1),np.uint8))[:,0]
    bands=[(int(a),int(b)) for a,b in runs(active) if b-a>20]
    assert len(bands)==10,bands
    # Layout boundaries chosen visually from this sheet, not from recognition output.
    left=[ [190,272,355,442,c,650] for c in [513,515,515,516,519,522,510,520,524,525] ]
    right=[[820,897,968,1043,1118,1240],[800,884,962,1043,1118,1240],
      [800,888,965,1046,1117,1240],[790,875,950,1028,1104,1230],
      [780,866,945,1025,1098,1230],[780,863,935,1025,1102,1230],
      [775,864,938,1020,1099,1230],[760,851,929,1015,1094,1230],
      [750,841,920,1005,1085,1230],[750,836,916,1003,1085,1230]]
    order=np.random.default_rng(20261120).permutation(10).tolist()
    row_split={r:('train' if i<6 else 'val' if i<8 else 'test') for i,r in enumerate(order)}
    rows=[];pixels=[];overlay=Image.fromarray(gray).convert('RGB');draw=ImageDraw.Draw(overlay)
    contact=Image.new('RGB',(1100,1120),'white');cd=ImageDraw.Draw(contact)
    font_path=os.environ.get('HWDB_FONT','C:/Windows/Fonts/msyh.ttc' if Path('C:/Windows/Fonts/msyh.ttc').exists() else 'DejaVuSans.ttf')
    font=ImageFont.truetype(font_path,17)
    colors={'train':'#1767aa','val':'#c17c0b','test':'#16805c'}
    suspicious=[]
    for row,(y0,y1) in enumerate(bands):
        for col,cuts in enumerate([left[row],right[row]]):
            a,b=cuts[0],cuts[-1];group=mask[y0:y1,a:b]
            count,labels,stats,centers=cv2.connectedComponentsWithStats(group.astype(np.uint8),8)
            assigned=[np.zeros_like(group) for _ in CHARS]
            for j in range(1,count):
                if stats[j,4]<2:continue
                cx=float(centers[j,0])+a;index=int(np.searchsorted(cuts,cx,side='right')-1)
                assert 0<=index<5
                if stats[j,2]>110:
                    suspicious.append({'row':row+1,'column':col+1,'component_width':int(stats[j,2]),'char':CHARS[index],
                        'action':'Visually confirmed touching 家/道; split connected component at annotated x boundary'})
                    assert row==6 and col==1,'Unexpected touching glyphs require visual review'
                    for target in [3,4]:
                        lo=cuts[target]-a;hi=cuts[target+1]-a
                        assigned[target][:,lo:hi][labels[:,lo:hi]==j]=1
                else:assigned[index][labels==j]=1
            for k,(char,part) in enumerate(zip(CHARS,assigned)):
                ys,xs=np.nonzero(part);assert len(xs)>=40,(row,col,char)
                box=[int(xs.min()+a),int(ys.min()+y0),int(xs.max()+a+1),int(ys.max()+y0+1)]
                # Keep every assigned component even where glyph bounding boxes overlap.
                selected=np.where(part>0,gray[y0:y1,a:b],255).astype(np.uint8)
                crop=selected[ys.min():ys.max()+1,xs.min():xs.max()+1]
                crop=np.pad(crop,2,constant_values=255)
                sample_id=f'target_r{row+1:02d}_c{col+1}_{k+1}'
                path=ROOT/'data/target_crops'/f'{sample_id}.png';Image.fromarray(crop).save(path)
                prepared=prepare_image(crop);pixels.append(prepared)
                rows.append({'id':sample_id,'label':1,'character':char,'writer':'target_A',
                    'source_kind':'personal_scan','source_file':str(SOURCE),'source_sha256':sha(SOURCE),
                    'page_id':'target_A_sheet01','group':f'target_A_sheet01_row{row+1:02d}',
                    'split':row_split[row],'row':row+1,'column':col+1,'box':box,
                    'crop_file':path.relative_to(ROOT).as_posix()})
                draw.rectangle(box,outline=colors[row_split[row]],width=2)
                tile=Image.fromarray(255-prepared).resize((80,80));x=(col*5+k)*110+15;y=row*112+2
                contact.paste(tile,(x,y));cd.text((x,y+80),f'{row+1}-{col+1} {char}',font=font,fill=colors[row_split[row]])
    overlay.save(ROOT/'figures/target_segmentation.jpg',quality=92)
    contact.save(ROOT/'figures/target_crops_review.png')
    write(ROOT/'results/segmentation_audit.json',{'target_count':len(rows),'row_bands':bands,'row_split':row_split,
        'character_order':CHARS,'manual_layout_x_boundaries':{'left':left,'right':right},
        'wide_components_to_review':suspicious,'review_status':'pending_visual_review',
        'scope':'Single physical sheet. Row grouping prevents a physical row from crossing splits; it does NOT provide independent acquisition-session testing.'})
    assert len(rows)==100
    partitions=read(BASE/'data_audit.json')['writer_split']
    writer_split={int(w):s for s,ws in partitions.items() for w in ws}
    assert len(writer_split)==300
    target_tags={c.encode('gb2312'):c for c in CHARS}
    began=time.monotonic();writers_done=0;counts={s:0 for s in partitions}
    for archive_name in ['Gnt1.1TrainPart1.zip','Gnt1.1TrainPart2.zip','Gnt1.1Test.zip']:
        with zipfile.ZipFile(GNT/archive_name) as z:
            for name in sorted(n for n in z.namelist() if n.lower().endswith('.gnt')):
                writer=int(Path(name).stem.split('-')[0]);split=writer_split[writer]
                data=z.read(name);offset=0;sample_index=0
                while offset<len(data):
                    size,tag,w,h=struct.unpack_from('<I2sHH',data,offset)
                    assert size==10+w*h and size>10
                    if tag in target_tags:
                        crop=np.frombuffer(data,dtype=np.uint8,count=w*h,offset=offset+10).reshape(h,w)
                        sample_id=f'casia_{writer:04d}_{sample_index:04d}'
                        path=ROOT/'data/other_crops'/f'{sample_id}.png';Image.fromarray(crop).save(path)
                        pixels.append(prepare_image(crop));counts[split]+=1
                        rows.append({'id':sample_id,'label':0,'character':target_tags[tag],
                            'writer':f'casia_{writer:04d}','source_kind':'CASIA_HWDB1.1','source_file':archive_name,
                            'archive_member':name,'source_sample_index':sample_index,'source_member_crc':z.getinfo(name).CRC,
                            'group':f'casia_{writer:04d}','split':split,'crop_file':path.relative_to(ROOT).as_posix()})
                    offset+=size;sample_index+=1
                assert offset==len(data)
                writers_done+=1
                if writers_done%60==0:print(f'Extracted {writers_done}/300 CASIA writers ({time.monotonic()-began:.1f}s)',flush=True)
    assert counts=={'train':1079,'val':120,'test':300},counts
    np.save(ROOT/'data/images.npy',np.stack(pixels))
    (ROOT/'data/samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    sets={s:{r['group'] for r in rows if r['split']==s} for s in partitions}
    assert not sets['train']&sets['val'] and not sets['train']&sets['test'] and not sets['val']&sets['test']
    audit={'created':'2026-11-20','characters':CHARS,'target_writer_id':'target_A','source_page_count':1,
        'target_source_sha256':sha(SOURCE),'counts':{s:{'target':sum(r['split']==s and r['label']==1 for r in rows),'other':sum(r['split']==s and r['label']==0 for r in rows),'other_writers':len({r['writer'] for r in rows if r['split']==s and r['label']==0})} for s in partitions},
        'samples_sha256':sha(ROOT/'data/samples.jsonl'),'pixels_sha256':sha(ROOT/'data/images.npy'),
        'splits_group_disjoint':True,'same_physical_positive_page_across_splits':True,
        'independent_target_writer_session_test_available':False,
        'important_limitation':'Target writer and image source are confounded. CASIA writer-disjoint testing is not a real-scanner or cross-session writer verification test.',
        'preprocessing':'Both raw CASIA GNT glyphs and target glyphs: Otsu binarization, tight foreground crop, aspect-preserving fit to 56 px, center in 64x64. Raw GNT avoids double resizing cached characters.',
        'other_source':'https://nlpr.ia.ac.cn/databases/handwriting/Offline_database.html',
        'pretrained_encoder_sha256':sha(BASE/'models/best.pt'),'pretrained_encoder_training_writer_ids':partitions['train'],
        'pretrained_encoder_validation_writer_ids':partitions['val'],'pretrained_encoder_test_writer_ids':partitions['test']}
    write(ROOT/'data_audit.json',audit)
    shutil.copy2(BASE/'models/best.pt',ROOT/'models/character_encoder.pt')
    shutil.copy2(BASE/'model.py',ROOT/'encoder.py')
    (ROOT/'.gitignore').write_text('data/\nmodels/\nfigures/\n__pycache__/\n*.log\n',encoding='utf-8')
    print(json.dumps(audit['counts'],ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Rebuild the original pilot dataset. The annotated row/column boundaries apply only to the original private target sheet; review new layouts before training.')
    parser.add_argument('--source-sheet',type=Path,default=SOURCE)
    parser.add_argument('--base-project',type=Path,default=BASE)
    parser.add_argument('--gnt-dir',type=Path,default=GNT)
    args=parser.parse_args();SOURCE=args.source_sheet;BASE=args.base_project;GNT=args.gnt_dir
    if not SOURCE.is_file():parser.error('Private source sheet is not bundled; supply --source-sheet for the original annotated sheet.')
    main()
