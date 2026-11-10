"""Summarize the frozen full-validation experiment after both routes finish."""
import csv
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from prepare_page_manifest import ROOT,read_jsonl,sha256,require
from prepare_pages import json_file

RUN=ROOT/'outputs/curved_validation_gpu_v1'
OLD=ROOT/'outputs/validation_v1'


def main():
    protocol=json.loads((ROOT/'reports/curved_validation_gpu_v1_protocol.json').read_text(encoding='utf-8'))
    for path,digest in protocol['sha256'].items():require(sha256(ROOT/path)==digest,'Frozen source/config/input changed: '+path)
    geometry=json.loads((RUN/'evaluation/geometry.json').read_text(encoding='utf-8'))
    predictions={p['page_id']:p for p in read_jsonl(RUN/'page_predictions.jsonl')}
    for page in predictions.values():require(sha256(ROOT/'data'/page['source_image_path'])==page['source_image_sha256'],'Recognized source page changed')
    vendor=json.loads((ROOT/'reports/vendor_extraction.json').read_text(encoding='utf-8'))
    checked=0
    for item in vendor['files']:
        if item['path'].endswith('.pyc'):continue
        require(sha256(ROOT/item['path'])==item['sha256'],'Vendor source/weight changed');checked+=1
    oldboxes={p['page_id']:p for p in read_jsonl(ROOT/'outputs/b0_val_v1/page_predictions.jsonl')}
    refs={p['page_id']:p for p in json.loads((RUN/'evaluation/references.json').read_text(encoding='utf-8'))}
    geometry_pages={p['page_id']:p for p in geometry['pages']}
    summary={'scope':'Full exposed validation, frozen B1 configuration, 120 processed / 99 scored pages; official test excluded',
             'geometry':{k:v for k,v in geometry.items() if k!='pages'},'routes':{},'boundary_angle_pages':[],
             'integrity':{'frozen_protocol_hashes_match':True,'source_pages_rechecked':120,'unchanged_vendor_files_excluding_pyc':checked},
             'cpu_gpu_bridge':json.loads((ROOT/'outputs/curved_validation_gpu_bridge_v1/comparison.json').read_text(encoding='utf-8'))}
    primary=[p for p in geometry['pages'] if p['valid_for_page_cer']]
    tp=sum(p['tp'] for p in primary);fp=sum(p['fp'] for p in primary);fn=sum(p['fn'] for p in primary)
    summary['primary_geometry']={'f1':2*tp/(2*tp+fp+fn),'tp':tp,'fp':fp,'fn':fn}
    summary['order_inversions']=sum(sum(a>b for i,a in enumerate([m['pred'] for m in sorted(p['matched_pairs'],key=lambda x:x['gt'])]) for b in [m['pred'] for m in sorted(p['matched_pairs'],key=lambda x:x['gt'])][i+1:]) for p in geometry['pages'])
    summary['same_line_count_pages']=sum(p['gt_lines']==p['pred_lines'] for p in geometry['pages'])
    summary['all_boxes_matched_pages']=sum(p['fp']==0 and p['fn']==0 for p in geometry['pages'])
    summary['boundary_angle_pages']=[p['page_id'] for p in predictions.values() if p['diagnostics'].get('at_search_boundary')]
    csvrows=[];cases=set()
    for route in ['a','b']:
        score=json.loads((RUN/f'evaluation/cer_{route}.json').read_text(encoding='utf-8'))
        status=json.loads((RUN/f'recognition/route_{route}/status.json').read_text(encoding='utf-8'))
        require(status['status']=='PASS' and score['scored_pages']==99,'Incomplete recognition or scoring')
        oldprov=json.loads((OLD/f'route_{route}/provenance.json').read_text(encoding='utf-8'))
        native=json.loads((RUN/f'recognition/route_{route}/provenance.json').read_text(encoding='utf-8'))['native']
        for key in ['route','decoder','batch_size','threads','vendor_sha256']:
            require(native[key]==oldprov[key],'Model/decoder settings changed: '+key)
        prior={(r['job']['page_id'],r['job']['image_sha256']):r for r in read_jsonl(OLD/f'route_{route}/line_predictions.jsonl')}
        same=[]
        for r in read_jsonl(RUN/f'recognition/route_{route}/line_predictions.jsonl'):
            require(sha256(Path(r['job']['image_path']))==r['job']['image_sha256'],'Changed recognized crop')
            old=prior.get((r['job']['page_id'],r['job']['image_sha256']))
            if old:same.append({'job_id':r['job']['job_id'],'same_text':r['text']==old['text']})
        rows=[p for p in score['per_page'] if p['included']]
        for p in rows:
            p['delta_edits_vs_b0']=p['candidate']['edits']-p['b0']['edits']
            p['delta_cer_pp_vs_b0']=100*p['delta_edits_vs_b0']/p['reference_characters']
            csvrows.append({'route':route,'page_id':p['page_id'],'characters':p['reference_characters'],
                            'gt_edits':p['gt']['edits'],'b0_edits':p['b0']['edits'],'b1_edits':p['candidate']['edits'],
                            'delta_edits':p['delta_edits_vs_b0'],'delta_cer_pp':p['delta_cer_pp_vs_b0']})
        improved=sum(p['delta_edits_vs_b0']<0 for p in rows);worse=sum(p['delta_edits_vs_b0']>0 for p in rows)
        bywriter={}
        for p in rows:
            writer=p['page_id'].split('--')[1].split('-')[0]
            w=bywriter.setdefault(writer,{'characters':0,'gt_edits':0,'b0_edits':0,'b1_edits':0})
            w['characters']+=p['reference_characters']
            for name,field in [('gt','gt_edits'),('b0','b0_edits'),('candidate','b1_edits')]:w[field]+=p[name]['edits']
        groups={}
        for label,subset in [('all_boxes_matched',[p for p in rows if geometry_pages[p['page_id']]['fp']==0 and geometry_pages[p['page_id']]['fn']==0]),
                             ('box_mismatch',[p for p in rows if geometry_pages[p['page_id']]['fp'] or geometry_pages[p['page_id']]['fn']])]:
            chars=sum(p['reference_characters'] for p in subset)
            groups[label]={'pages':len(subset),'characters':chars,'cer':{name:sum(p[name]['edits'] for p in subset)/max(chars,1) for name in ['gt','b0','candidate']}}
        regressions=sorted([p for p in rows if p['delta_edits_vs_b0']>0],key=lambda p:p['delta_edits_vs_b0'],reverse=True)
        improvements=sorted(rows,key=lambda p:p['delta_edits_vs_b0'])[:5]
        residuals=sorted(rows,key=lambda p:p['candidate']['edits']-p['gt']['edits'],reverse=True)[:5]
        cases.update(p['page_id'] for p in regressions[:2]+improvements[:1]+residuals[:2])
        summary['routes'][route]={'metrics':score['metrics'],'processed_pages':120,'scored_pages':99,'characters':27928,
                                 'error_types':{name:{k:sum(p[name][k] for p in rows) for k in ['substitutions','deletions','insertions']} for name in ['gt','b0','candidate']},
                                 'zero_error_pages':{name:sum(p[name]['edits']==0 for p in rows) for name in ['gt','b0','candidate']},
                                 'improved_pages':improved,'worse_pages':worse,'tied_pages':99-improved-worse,
                                 'writers':bywriter,'geometry_groups':groups,'top_regressions':regressions[:5],
                                 'top_improvements':improvements,'largest_gaps_vs_gt':residuals,'same_pixel_controls':same,'execution':status,
                                 'cached_control_receipts':{f:sha256(OLD/f'route_{route}'/f) for f in ['provenance.json','line_predictions.jsonl','page_predictions.jsonl']}}
    target=RUN/'analysis';target.mkdir(exist_ok=True)
    with (target/'per_page_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    font=ImageFont.truetype('arial.ttf',28)
    for page in sorted(cases):
        source=ROOT/'data'/predictions[page]['source_image_path']
        panels=[]
        for variant in ['B0','B1']:
            im=Image.open(source).convert('RGB');draw=ImageDraw.Draw(im)
            if variant=='B0':
                for l in oldboxes[page]['lines']:draw.rectangle(tuple(l['bbox_xyxy']),outline=(220,70,20),width=4)
            else:
                for l in predictions[page]['lines']:
                    pts=[tuple(p) for p in l['polygon']];draw.line(pts+[pts[0]],fill=(0,150,40),width=4)
            im.thumbnail((750,1050));panel=Image.new('RGB',(750,1100),'white');panel.paste(im,(0,45))
            ImageDraw.Draw(panel).text((10,8),variant+' '+page.split('--')[1],font=font,fill='black');panels.append(panel)
        canvas=Image.new('RGB',(1500,1100),'white');canvas.paste(panels[0],(0,0));canvas.paste(panels[1],(750,0));canvas.save(target/f'{page}.png')
        strips=[]
        for line in predictions[page]['lines']:
            im=Image.open(line['image_path']).convert('RGB');im.thumbnail((1300,160))
            strip=Image.new('RGB',(1400,im.height+40),'white');strip.paste(im,(60,38))
            ImageDraw.Draw(strip).text((8,4),f"B1 line {line['order']+1}",font=font,fill='black');strips.append(strip)
        sheet=Image.new('RGB',(1400,sum(p.height for p in strips)),'white');y=0
        for strip in strips:sheet.paste(strip,(0,y));y+=strip.height
        sheet.save(target/f'{page}--b1-crops.png')
        texts={'page_id':page,'reference':refs[page]['reference']}
        for route in ['a','b']:
            texts[route]={'b1':next(p for p in read_jsonl(RUN/f'recognition/route_{route}/page_predictions.jsonl') if p['page_id']==page),
                          'controls':[p for p in read_jsonl(OLD/f'route_{route}/page_predictions.jsonl') if p['page_id']==page]}
        json_file(target/f'{page}.json',texts)
    json_file(target/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['routes','geometry']},ensure_ascii=False))
    for route,result in summary['routes'].items():print(route,result['metrics'],'wins/ties/losses',result['improved_pages'],result['tied_pages'],result['worse_pages'])


if __name__=='__main__':main()
