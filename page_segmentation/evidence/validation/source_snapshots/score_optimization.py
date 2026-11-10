"""Score only the identical small page population, with frozen cached GT/B0 controls."""
import argparse
import json
from pathlib import Path

from evaluate_pages import character_edits
from prepare_page_manifest import ROOT,read_jsonl,require,sha256
from prepare_pages import json_file


def score(run,route,baseline,previous=None):
    refs={r['page_id']:r for r in json.loads((run/'evaluation/references.json').read_text(encoding='utf-8'))}
    preds=read_jsonl(run/f'recognition/route_{route}/page_predictions.jsonl')
    status=json.loads((run/f'recognition/route_{route}/status.json').read_text(encoding='utf-8'))
    require(status['status'] in ['PASS','COMPLETE_WITH_ERRORS'],'Recognition incomplete')
    old={(r['page_id'],r['input_kind']):r for r in read_jsonl(baseline/f'route_{route}/page_predictions.jsonl')}
    prior={r['page_id']:r for r in read_jsonl(previous/f'recognition/route_{route}/page_predictions.jsonl')} if previous else None
    records=[]
    for pred in preds:
        page=pred['page_id'];ref=refs[page]
        if not ref['valid_for_page_cer']:
            records.append({'page_id':page,'included':False,'reason':ref['exclusion_reason']});continue
        row={'page_id':page,'included':True,'reference_characters':len(ref['reference']),'failed_lines':pred['failed_lines']}
        for name,text in [('gt',old[page,'gt_line']['text']),('b0',old[page,'b0_line']['text']),('candidate',pred['text'])]:
            row[name]=character_edits(ref['reference'],text)
        if prior:row['previous']=character_edits(ref['reference'],prior[page]['text'])
        records.append(row)
    primary=[r for r in records if r['included']];chars=sum(r['reference_characters'] for r in primary)
    metrics={name:{'edits':sum(r[name]['edits'] for r in primary),'cer':sum(r[name]['edits'] for r in primary)/max(1,chars)} for name in ['gt','b0','candidate']+(['previous'] if prior else [])}
    full_validation=json.loads((run/'config.json').read_text(encoding='utf-8')).get('evaluation',{}).get('full_validation',False)
    if full_validation:
        expected={r['page_id'] for r in read_jsonl(ROOT/'data/manifests/val_images.jsonl')}
        require(set(refs)==expected and {p['page_id'] for p in preds}==expected,'Full validation inventory differs')
        require(len(preds)==120 and len(primary)==99 and chars==27928,'Frozen validation scoring population differs')
    result={'scope':'Full 120-page validation; fixed 99 eligible pages; not official test' if full_validation else 'Small exposed training development/check population only; not full validation or official test',
            'route':route,'processed_pages':len(preds),'scored_pages':len(primary),'reference_characters':chars,
            'metrics':metrics,'delta_vs_b0_percentage_points':100*(metrics['candidate']['cer']-metrics['b0']['cer']),
            'failed_lines':sum(p['failed_lines'] for p in preds),'per_page':records,
            'baseline_provenance_sha256':sha256(baseline/f'route_{route}/provenance.json')}
    json_file(run/f'evaluation/cer_{route}.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='per_page'},indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--route',choices=['a','b'],default='b');parser.add_argument('--previous',type=Path)
    parser.add_argument('--baseline',type=Path,default=ROOT/'outputs/integration_dev8_v1')
    args=parser.parse_args();score(args.run,args.route,args.baseline,args.previous)
