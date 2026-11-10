from release_data import font
from release_data import DATA_ROOT
"""Score four completed same-device test groups without changing test parameters."""
import csv
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from prepare_page_manifest import ROOT,read_jsonl,require,sha256
from prepare_pages import json_file
from evaluate_pages import character_edits

RUN=ROOT/'outputs/b1_official_test_gpu_v1'


def main():
    protocol_path=RUN/'effective_protocol.json' if (RUN/'effective_protocol.json').exists() else RUN/'protocol.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    for name,digest in protocol['source_sha256'].items():require(sha256(ROOT/name)==digest,'Frozen source changed: '+name)
    require(sha256(RUN/'frozen_config.json')==protocol['config_sha256'],'Frozen config changed')
    require(sha256(RUN/'references_evaluation_only.json')==protocol['reference_sha256'],'References changed')
    refs={r['page_id']:r for r in json.loads((RUN/'references_evaluation_only.json').read_text(encoding='utf-8'))}
    for row in read_jsonl(ROOT/'data/manifests/test_pages_ready.jsonl'):
        require(sha256(DATA_ROOT/row['source'])==row['source_sha256'],'Source DGRL changed')
        require(sha256(ROOT/'data'/row['image_path'])==row['image_sha256'],'Source page PNG changed')
    primary={p for p,r in refs.items() if r['valid_for_page_cer']}
    chars=sum(len(refs[p]['reference']) for p in primary)
    require(len(refs)==300 and len(primary)==253 and chars==72053,'Frozen scoring population differs')
    vendor_count=0
    from recognize_pages import VENDOR
    for route in ['a','b']:
        base=VENDOR/('segmentation/runtime' if route=='a' else 'crnn_ctc')
        for name,digest in protocol['native'][route]['vendor_sha256'].items():
            require(sha256(base/name)==digest,'Frozen recognizer asset changed')
            vendor_count+=1
    geom=json.loads((RUN/'b1/evaluation/geometry.json').read_text(encoding='utf-8'))
    geom_pages={r['page_id']:r for r in geom['pages']}
    summary={'scope':'Fixed previously viewed official HWDB2.1Test; same-device GT/B1, no B0 and no test selection',
             'processed_pages':300,'primary_pages':253,'excluded_pages':47,'reference_characters':chars,
             'geometry':{k:v for k,v in geom.items() if k!='pages'},'groups':{},'routes':{},
             'integrity':{'frozen_source_and_config_match':True,'source_pages_rechecked':300,'unchanged_vendor_files_excluding_pyc':vendor_count}}
    gprimary=[geom_pages[p] for p in primary]
    tp=sum(r['tp'] for r in gprimary);fp=sum(r['fp'] for r in gprimary);fn=sum(r['fn'] for r in gprimary)
    summary['primary_geometry']={'f1':2*tp/max(1,2*tp+fp+fn),'tp':tp,'fp':fp,'fn':fn}
    summary['same_line_count_pages']=sum(r['gt_lines']==r['pred_lines'] for r in geom['pages'])
    summary['all_boxes_matched_pages']=sum(not r['fp'] and not r['fn'] for r in geom['pages'])
    inversions=0
    for r in geom['pages']:
        ordered=[m['pred'] for m in sorted(r['matched_pairs'],key=lambda x:x['gt'])]
        inversions+=sum(a>b for i,a in enumerate(ordered) for b in ordered[i+1:])
    summary['matched_order_inversions']=inversions
    b1_predictions={r['page_id']:r for r in read_jsonl(RUN/'b1/page_predictions.jsonl')}
    summary['boundary_angle_pages']=[p for p,r in b1_predictions.items() if r['diagnostics'].get('at_search_boundary')]
    page_outputs={};page_edits={};csvrows=[];bywriter=[];valid_line_csv=[]
    for kind in ['gt','b1']:
        expected={j['job_id']:j for j in read_jsonl(RUN/kind/'jobs.jsonl')}
        require(len(expected)==len(read_jsonl(RUN/kind/'jobs.jsonl')),'Duplicate expected jobs')
        for route in ['a','b']:
            name=f'{kind}_{route}';folder=RUN/'groups'/name
            status=json.loads((folder/'status.json').read_text(encoding='utf-8'))
            require(status['status'] in ['PASS','COMPLETE_WITH_ERRORS'] and status['pages']==300,'Group incomplete')
            prov=json.loads((folder/'provenance.json').read_text(encoding='utf-8'))
            require(prov['native']==protocol['native'][route],'Recognizer settings changed')
            records=read_jsonl(folder/'line_predictions.jsonl');outputs=read_jsonl(folder/'page_predictions.jsonl')
            require(len(records)==len(expected) and {r['job']['job_id'] for r in records}==set(expected),'Missing/duplicate lines')
            require(all(r['job']==expected[r['job']['job_id']] for r in records),'Job payload changed')
            require(len(outputs)==300 and {r['page_id'] for r in outputs}==set(refs),'Missing/duplicate pages')
            output_index={r['page_id']:r for r in outputs};page_outputs[name]=output_index
            lines_by_page={p:[] for p in refs}
            for r in records:
                require(sha256(Path(r['job']['image_path']))==r['job']['image_sha256'],'Crop changed')
                lines_by_page[r['job']['page_id']].append(r)
            details=[]
            for page in sorted(refs):
                ordered=sorted(lines_by_page[page],key=lambda r:r['job']['order'])
                require(output_index[page]['text']==''.join(r['text'] for r in ordered),'Page assembly differs')
                if page not in primary:
                    details.append({'page_id':page,'included':False,'reason':refs[page]['exclusion_reason']});continue
                result=character_edits(refs[page]['reference'],output_index[page]['text'])
                row={'page_id':page,'writer':refs[page]['writer'],'included':True,
                     'reference_characters':len(refs[page]['reference']),**result}
                details.append(row);csvrows.append({'group':name,**row})
            eligible=[r for r in details if r['included']]
            metric={k:sum(r[k] for r in eligible) for k in ['edits','substitutions','deletions','insertions']}
            metric.update({'cer':metric['edits']/chars,'exact_pages':sum(not r['edits'] for r in eligible)})
            require(metric['edits']==metric['substitutions']+metric['deletions']+metric['insertions'],'S/D/I mismatch')
            page_edits[name]={r['page_id']:r for r in eligible}
            summary['groups'][name]={'metrics':metric,'processed_pages':300,'scored_pages':253,
                                     'reference_characters':chars,'jobs':len(records),'failed_lines':status['failed_lines'],
                                     'provenance_sha256':sha256(folder/'provenance.json'),
                                     'results_sha256':sha256(folder/'line_predictions.jsonl')}
            json_file(folder/'page_evaluation.json',{'scope':'253 complete-valid pages; raw Unicode CER','metrics':metric,'pages':details})
            for writer in sorted({r['writer'] for r in eligible}):
                subset=[r for r in eligible if r['writer']==writer];n=sum(r['reference_characters'] for r in subset)
                bywriter.append({'group':name,'writer':writer,'pages':len(subset),'reference_characters':n,
                                 'edits':sum(r['edits'] for r in subset),'cer':sum(r['edits'] for r in subset)/n})
            if kind=='gt':
                scored=[]
                for page in sorted(refs):
                    ordered=sorted(lines_by_page[page],key=lambda r:r['job']['order'])
                    require(len(ordered)==len(refs[page]['lines']),'GT line inventory differs')
                    for line,result in zip(refs[page]['lines'],ordered):
                        require(line['order']==result['job']['order'],'GT line order differs')
                        if line['valid_for_cer']:
                            e=character_edits(line['text'],result['text'])
                            scored.append({'page_id':page,'order':line['order'],'reference_characters':len(line['text']),**e})
                n=sum(r['reference_characters'] for r in scored)
                require(len(scored)==3432 and n==83761,'Historical valid GT line population differs')
                summary['groups'][name]['all_valid_gt_line_metrics']={'lines':3432,'reference_characters':n,
                    'edits':sum(r['edits'] for r in scored),'cer':sum(r['edits'] for r in scored)/n}
                valid_line_csv.extend({'route':route,**r} for r in scored)
    cases=set()
    for route in ['a','b']:
        gt=page_edits[f'gt_{route}'];b1=page_edits[f'b1_{route}'];paired=[]
        for page in sorted(primary):
            paired.append({'page_id':page,'characters':gt[page]['reference_characters'],
                           'gt_edits':gt[page]['edits'],'b1_edits':b1[page]['edits'],
                           'delta_edits':b1[page]['edits']-gt[page]['edits']})
        largest=sorted(paired,key=lambda r:r['delta_edits'],reverse=True)[:5]
        smallest=sorted(paired,key=lambda r:r['delta_edits'])[:5]
        cases.update(r['page_id'] for r in largest[:3]+smallest[:1])
        matched=[p for p in primary if not geom_pages[p]['fp'] and not geom_pages[p]['fn']]
        groups={}
        for label,pages in [('all_boxes_matched',matched),('box_mismatch',sorted(primary-set(matched)))]:
            n=sum(gt[p]['reference_characters'] for p in pages)
            groups[label]={'pages':len(pages),'reference_characters':n,
                           'gt_cer':sum(gt[p]['edits'] for p in pages)/max(1,n),
                           'b1_cer':sum(b1[p]['edits'] for p in pages)/max(1,n)}
        summary['routes'][route]={'b1_minus_gt_cer_pp':100*(summary['groups'][f'b1_{route}']['metrics']['cer']-summary['groups'][f'gt_{route}']['metrics']['cer']),
                                 'b1_better_pages':sum(r['delta_edits']<0 for r in paired),
                                 'equal_edit_pages':sum(r['delta_edits']==0 for r in paired),
                                 'b1_worse_pages':sum(r['delta_edits']>0 for r in paired),
                                 'largest_input_gaps':largest,'b1_improvement_examples':smallest,'geometry_groups':groups}
    dest=RUN/'analysis';dest.mkdir(exist_ok=True)
    for filename,rows in [('per_page.csv',csvrows),('per_writer.csv',bywriter),('valid_gt_lines.csv',valid_line_csv)]:
        with (dest/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    font=font(24)
    for page in sorted(cases):
        pred=b1_predictions[page];image=Image.open(ROOT/'data'/pred['source_image_path']).convert('RGB')
        draw=ImageDraw.Draw(image)
        for line in pred['lines']:
            poly=[tuple(p) for p in line['polygon']];draw.line(poly+[poly[0]],fill=(0,150,40),width=4)
        image.thumbnail((850,1150));image.save(dest/f'{page}--b1-boxes.png')
        strips=[]
        for line in pred['lines']:
            crop=Image.open(line['image_path']).convert('RGB');crop.thumbnail((1300,160))
            strip=Image.new('RGB',(1400,crop.height+40),'white');strip.paste(crop,(60,38))
            ImageDraw.Draw(strip).text((8,4),f"B1 line {line['order']+1}",font=font,fill='black');strips.append(strip)
        if strips:
            sheet=Image.new('RGB',(1400,sum(p.height for p in strips)),'white');y=0
            for strip in strips:sheet.paste(strip,(0,y));y+=strip.height
            sheet.save(dest/f'{page}--b1-crops.png')
        json_file(dest/f'{page}.json',{'reference':refs[page],
                   'predictions':{name:outputs[page] for name,outputs in page_outputs.items()},'geometry':geom_pages[page]})
    json_file(dest/'summary.json',summary)
    print(json.dumps({'scope':summary['scope'],'groups':{k:v['metrics'] for k,v in summary['groups'].items()},
                      'geometry_f1':geom['f1']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
