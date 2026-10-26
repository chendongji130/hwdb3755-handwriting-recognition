"""Frozen final evaluation: raw Unicode, paired historical predictions, no selection."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, hashlib, json, math, os, unicodedata
import numpy as np


def digest_file(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def signed(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temporary,path)


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_csv(path,records):
    if not records:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


def character_group(char):
    value=ord(char)
    if 0x3400<=value<=0x9fff or 0x20000<=value<=0x323af:return 'Han'
    category=unicodedata.category(char)
    if category=='Nd':return 'digit'
    if category.startswith('P'):return 'punctuation'
    if 'LATIN' in unicodedata.name(char,''):return 'Latin'
    return 'other'


def align_text(reference,hypothesis):
    """Deterministic unit-cost Unicode Levenshtein alignment; no normalization."""
    m,n=len(reference),len(hypothesis)
    dp=np.zeros((m+1,n+1),dtype=np.int32)
    dp[:,0]=np.arange(m+1);dp[0,:]=np.arange(n+1)
    for i,x in enumerate(reference,1):
        for j,y in enumerate(hypothesis,1):
            dp[i,j]=min(dp[i-1,j]+1,dp[i,j-1]+1,dp[i-1,j-1]+(x!=y))
    operations=[];i,j=m,n
    while i or j:
        if i and j and reference[i-1]==hypothesis[j-1] and dp[i,j]==dp[i-1,j-1]:
            kind='match';ri,pi=i-1,j-1;i-=1;j-=1
        elif i and j and dp[i,j]==dp[i-1,j-1]+1:
            kind='substitution';ri,pi=i-1,j-1;i-=1;j-=1
        elif i and dp[i,j]==dp[i-1,j]+1:
            kind='deletion';ri,pi=i-1,None;i-=1
        else:kind='insertion';ri,pi=None,j-1;j-=1
        operations.append({'operation':kind,'reference_index':ri,'prediction_index':pi,
                           'reference_character':reference[ri] if ri is not None else None,
                           'prediction_character':hypothesis[pi] if pi is not None else None})
    operations.reverse();counts=Counter(o['operation'] for o in operations)
    metrics={'reference_characters':m,'substitutions':counts['substitution'],'deletions':counts['deletion'],
             'insertions':counts['insertion'],'edits':int(dp[m,n])}
    assert metrics['edits']==metrics['substitutions']+metrics['deletions']+metrics['insertions']
    return metrics,operations


def score_prediction(row,text,training_text_set):
    counts,_=align_text(row['text'],text)
    return {'id':row['id'],'writer':row['writer'],'source':row['source'],'line_index':row['line_index'],
            'reference':row['text'],'prediction':text,'included_in_primary_cer':not row['invalid_label_indices'] and bool(row['text']),
            'invalid_label_indices':row['invalid_label_indices'],'exact_match':row['text']==text,
            'exact_training_text_overlap':row['text'] in training_text_set,**counts}


def aggregate(records):
    good=[r for r in records if r['included_in_primary_cer']]
    total={k:sum(r[k] for r in good) for k in ['reference_characters','substitutions','deletions','insertions','edits']}
    return {'lines':len(good),**total,'cer':total['edits']/total['reference_characters'] if total['reference_characters'] else None,
            'exact_lines':sum(r['exact_match'] for r in good),
            'exact_line_accuracy':sum(r['exact_match'] for r in good)/len(good) if good else None}


def group_metrics(records):
    counts=defaultdict(Counter)
    for record in records:
        if not record['included_in_primary_cer']:continue
        _,operations=align_text(record['reference'],record['prediction'])
        for operation in operations:
            char=operation['reference_character'] or operation['prediction_character']
            counts[character_group(char)][operation['operation']]+=1
    rows=[]
    for group,count in sorted(counts.items()):
        n=sum(count[k] for k in ['match','substitution','deletion'])
        rows.append({'character_type':group,'reference_characters':n,'matched_reference_characters':count['match'],
                     'substitutions':count['substitution'],'deletions':count['deletion'],'insertions_by_output_type':count['insertion'],
                     'reference_match_fraction':count['match']/n if n else None,
                     'scope':'edit-alignment character-group diagnostic, not isolated-character classification accuracy'})
    return rows


def per_writer_metrics(records):
    by_writer=defaultdict(list)
    for record in records:by_writer[record['writer']].append(record)
    return [{'writer':writer,**aggregate(rs)} for writer,rs in sorted(by_writer.items())]


def compare_paired(old,new,bootstrap_samples=2000):
    a={r['id']:r for r in old if r['included_in_primary_cer']}
    b={r['id']:r for r in new if r['included_in_primary_cer']}
    assert a.keys()==b.keys(),'Historical comparison must use identical valid IDs'
    writers=defaultdict(lambda:[0,0])
    changes=[]
    for key in a:
        assert a[key]['reference']==b[key]['reference'] and a[key]['writer']==b[key]['writer']
        delta=b[key]['edits']-a[key]['edits']
        writers[a[key]['writer']][0]+=delta;writers[a[key]['writer']][1]+=a[key]['reference_characters']
        changes.append({'id':key,'writer':a[key]['writer'],'old_edits':a[key]['edits'],
                        'new_edits':b[key]['edits'],'new_minus_old_edits':delta})
    total_n=sum(r['reference_characters'] for r in a.values())
    delta=sum(r['new_minus_old_edits'] for r in changes)
    ci=None
    if len(writers)>=2 and total_n:
        values=np.asarray(list(writers.values()),dtype=float)
        rng=np.random.default_rng(2026)
        samples=rng.integers(len(values),size=(bootstrap_samples,len(values)))
        totals=values[samples].sum(1)
        ratios=100*totals[:,0]/totals[:,1]
        ci=np.quantile(ratios,[.025,.975]).tolist()
    return {'same_valid_lines':len(a),'reference_characters':total_n,'new_minus_old_edits':delta,
            'new_minus_old_CER_percentage_points':100*delta/total_n if total_n else None,
            'improved_lines':sum(r['new_minus_old_edits']<0 for r in changes),
            'worse_lines':sum(r['new_minus_old_edits']>0 for r in changes),
            'unchanged_edit_count_lines':sum(r['new_minus_old_edits']==0 for r in changes),
            'improved_writers':sum(v[0]<0 for v in writers.values()),'worse_writers':sum(v[0]>0 for v in writers.values()),
            'paired_writer_bootstrap_95pct_CI_percentage_points':ci,'bootstrap_samples':bootstrap_samples,
            'bootstrap_unit':'writer, sampled with replacement; paired difference on this already-viewed test set',
            'not_used_for_model_selection':True},changes


def page_diagnostics(records,source_line_counts):
    groups=defaultdict(list)
    for record in records:groups[record['source']].append(record)
    rows=[]
    for source,rs in sorted(groups.items()):
        rs=sorted(rs,key=lambda r:r['line_index'])
        complete=(len(rs)==source_line_counts[source] and [r['line_index'] for r in rs]==list(range(source_line_counts[source])))
        eligible=complete and all(r['included_in_primary_cer'] for r in rs)
        reference=''.join(r['reference'] for r in rs);prediction=''.join(r['prediction'] for r in rs)
        # Long-page alignment is only needed on complete eligible pages.
        counts=align_text(reference,prediction)[0] if eligible else None
        rows.append({'source':source,'writer':rs[0]['writer'],'selected_lines':len(rs),
                     'expected_lines':source_line_counts[source],'complete_GT_line_coverage':complete,
                     'eligible_for_page_metric':eligible,'exact_page_text':reference==prediction if eligible else None,
                     'reference_characters':len(reference) if eligible else None,'edits':counts['edits'] if counts else None,
                     'reference':reference,'prediction':prediction})
    good=[r for r in rows if r['eligible_for_page_metric']]
    n=sum(r['reference_characters'] for r in good);edits=sum(r['edits'] for r in good)
    summary={'pages':len(good),'reference_characters':n,'edits':edits,'cer':edits/n if n else None,
             'exact_pages':sum(r['exact_page_text'] for r in good),
             'exact_page_accuracy':sum(r['exact_page_text'] for r in good)/len(good) if good else None,
             'excluded_pages':len(rows)-len(good),
             'scope':'GT line regions and GT order concatenated without separators; not whole-page detection/OCR',
             'not_used_for_model_selection':True}
    return summary,rows


def verify_cached_record(obj,row,signature,source_sha,training_text_set):
    assert obj['payload_sha256']==signed({k:v for k,v in obj.items() if k!='payload_sha256'})
    assert obj['signature']==signature and obj['id']==row['id'] and obj['source_sha256']==source_sha
    assert obj['prediction_sha256']==signed(obj['prediction'])
    assert obj['record']==score_prediction(row,obj['prediction']['text'],training_text_set)
    assert len(obj['prediction']['text'])==len(obj['prediction']['boxes'])==len(obj['prediction']['characters'])
    assert ''.join(c['character'] for c in obj['prediction']['characters'])==obj['prediction']['text']
    assert obj['source_line_count']>row['line_index'] and obj['inference_seconds']>=0
    return obj
