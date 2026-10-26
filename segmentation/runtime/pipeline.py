from pathlib import Path
from collections import Counter,defaultdict,OrderedDict
from functools import lru_cache
import os,sys,json,hashlib,platform,time,csv,math
import numpy as np
import torch
from PIL import Image
from model import CharacterCNN
from preprocessing import prepare_image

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



from pathlib import Path
import os,sys,json,hashlib,platform
import numpy as np
import time, csv
CONFIG = {'seed': 2026, 'foreground_threshold': 200, 'minimum_blank_columns': 2,
          'crop_padding': 2, 'batch_size': 256, 'method': 'cnn_scored_candidate_lattice',
          'evaluation': 'fixed dev_100 validation subset; exclude whole invalid-label lines from primary CER'}
np.random.seed(CONFIG['seed'])

DP_CONFIG = {'character_width_to_component_height': 0.95,
             'minimum_width_ratio': 0.20, 'maximum_width_ratio': 1.90,
             'candidate_step_ratio': 0.15, 'width_penalty': 3.0,
             'cut_ink_penalty': 5.0, 'per_segment_cost': 0.10}
CONFIG['width_dp'] = DP_CONFIG

LATTICE_CONFIG = {'candidate_step_ratio': 0.20, 'max_incoming_per_node': 8,
                  'max_width_ratio': 2.10, 'min_width_ratio': 0.18,
                  'width_weight': 1.50, 'cut_ink_weight': 2.0,
                  'glyph_height_weight': 1.0, 'recognition_weight': 1.0,
                  'per_character_cost': -0.25, 'probability_floor': 1e-6}
CONFIG['recognition_lattice']=LATTICE_CONFIG

from collections import Counter, defaultdict
from functools import lru_cache
LM_CONFIG = {'unigram_alpha': 0.1, 'bigram_strength': 5.0, 'trigram_strength': 5.0,
             'interpolation': [0.1, 0.3, 0.6], 'top_k': 5, 'beam_width': 32,
             'lambda_grid': [0.0, 0.05, 0.1, 0.2, 0.4], 'tuning_writers': 8}
CONFIG['method'] = 'cnn_geometry_character_ngram_joint_beam'
CONFIG['language_model'] = LM_CONFIG
"""Image-only scale estimator, activated only when the legacy CC gate fails."""
import numpy as np
from scipy import ndimage

SCALE_CONFIG = {
    'minimum_component_area': 8, 'minimum_component_height': 3,
    'component_height_percentile': 85.0,
    'window_width_to_component_height': 1.25, 'window_stride_ratio': 0.5,
    'minimum_window_ink': 16, 'window_y_quantiles': [0.02, 0.98],
    'minimum_components_for_single_scale': 4, 'minimum_windows_for_single_scale': 3,
    'maximum_window_IQR_ratio': 1.75, 'maximum_cc_local_ratio': 1.8,
    'uncertain_height_factors': [0.8, 1.0, 1.25],
}

def estimate_local_scale(image, threshold=200, config=None):
    """No transcript, character count, writer identity or model scores are inputs.

    Keep the old height exactly when its original gate has usable components.
    Otherwise use a high CC-height percentile and median local vertical envelope.
    A few fixed scale alternatives are retained only when image statistics disagree.
    Confidence flags are engineering heuristics, not calibrated probabilities.
    """
    cfg = SCALE_CONFIG if config is None else config
    mask = np.asarray(image.convert('L')) < threshold
    occupied = np.flatnonzero(mask.any(axis=0))
    if not len(occupied):
        return {'blank': True, 'changed': False, 'legacy_height_fallback': False,
                'glyph_height_hypotheses': [], 'estimator': 'blank'}
    local = mask[:, occupied[0]:occupied[-1]+1]
    occupied_y = np.flatnonzero(local.any(axis=1))
    line_height = int(occupied_y[-1]-occupied_y[0]+1)
    labels, _ = ndimage.label(local, structure=np.ones((3,3)))
    areas = np.bincount(labels.ravel())
    components = []
    measurement_ids = []
    for k, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is not None:
            h,w,a=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start,int(areas[k])
            components.append((h,w,a))
            if h >= cfg['minimum_component_height'] and w >= 2 and a >= cfg['minimum_component_area']:
                measurement_ids.append(k)
    legacy_heights = [h for h,w,a in components if h >= 0.45*line_height and w >= 2]
    legacy_height = float(np.median(legacy_heights) if legacy_heights else line_height)
    common = {'blank': False, 'line_ink_height': line_height,
              'legacy_glyph_height': legacy_height, 'legacy_qualified_components': len(legacy_heights),
              'legacy_height_fallback': not bool(legacy_heights), 'component_count': len(components)}
    if legacy_heights:
        return {**common, 'changed': False, 'estimator': 'legacy_gate_preserved',
                'glyph_height_hypotheses': [legacy_height], 'uncertain': False,
                'uncertainty_reasons': []}
    heights = [h for h,w,a in components if h >= cfg['minimum_component_height']
               and w >= 2 and a >= cfg['minimum_component_area']]
    # No full-line-height fallback in the new branch. A column-local envelope
    # handles tiny/sparse foreground if all CCs are too small for the main pool.
    cc_height = float(np.percentile(heights, cfg['component_height_percentile'])) if heights else None
    if cc_height is None:
        column_spans = []
        for col in np.flatnonzero(local.any(axis=0)):
            ys = np.flatnonzero(local[:,col])
            column_spans.append(int(ys[-1]-ys[0]+1))
        cc_height = max(4.0, float(np.median(column_spans)))
    window_width = max(8, int(round(cc_height*cfg['window_width_to_component_height'])))
    stride = max(2, int(round(window_width*cfg['window_stride_ratio'])))
    # Remove tiny components ONLY from the scale measurement mask. Original
    # grayscale pixels are always preserved in graph crops and CNN inputs.
    measurement_mask = np.isin(labels,measurement_ids) if measurement_ids else local
    spans = []
    for start in range(0, local.shape[1], stride):
        patch = measurement_mask[:,start:min(local.shape[1],start+window_width)]
        ys = np.nonzero(patch)[0]
        if len(ys) < cfg['minimum_window_ink']: continue
        lo,hi = np.quantile(ys,cfg['window_y_quantiles'])
        spans.append(float(hi-lo+1))
    local_height = float(np.median(spans)) if spans else cc_height
    estimate = max(4.0, cc_height, local_height)
    reasons = []
    if len(heights) < cfg['minimum_components_for_single_scale']: reasons.append('few_usable_components')
    if len(spans) < cfg['minimum_windows_for_single_scale']: reasons.append('few_usable_local_windows')
    if spans:
        q25,q75 = np.percentile(spans,[25,75])
        if q75/max(1.0,q25) > cfg['maximum_window_IQR_ratio']: reasons.append('local_height_spread')
    if max(cc_height,local_height)/max(1.0,min(cc_height,local_height)) > cfg['maximum_cc_local_ratio']:
        reasons.append('component_local_disagreement')
    factors = cfg['uncertain_height_factors'] if reasons else [1.0]
    hypotheses = sorted({max(4.0,float(estimate*f)) for f in factors})
    return {**common, 'changed': True, 'estimator': 'CC_percentile_and_local_envelope',
            'usable_components': len(heights), 'cc_height_percentile': cc_height,
            'local_window_width': window_width, 'usable_local_windows': len(spans),
            'median_local_envelope': local_height, 'primary_glyph_height': estimate,
            'glyph_height_hypotheses': hypotheses, 'uncertain': bool(reasons),
            'uncertainty_reasons': reasons}

CONFIG['local_scale']=SCALE_CONFIG
def segment_line(image, threshold=200, min_gap=2, padding=2):
    """Image-only input. Return xyxy boxes, original grayscale crops and column projection."""
    gray = np.asarray(image.convert('L'))
    mask = gray < threshold
    projection = mask.sum(axis=0)
    occupied = np.flatnonzero(projection > 0)
    if not len(occupied):
        return [], [], projection
    # Split occupied columns only when the intervening blank run is wide enough.
    starts = [int(occupied[0])]
    ends = []
    for previous, current in zip(occupied[:-1], occupied[1:]):
        if int(current-previous-1) >= min_gap:
            ends.append(int(previous)+1)
            starts.append(int(current))
    ends.append(int(occupied[-1])+1)
    boxes, crops = [], []
    h, w = gray.shape
    for left, right in zip(starts, ends):
        y = np.flatnonzero(mask[:, left:right].any(axis=1))
        if not len(y):
            continue
        box = (max(0, left-padding), max(0, int(y[0])-padding),
               min(w, right+padding), min(h, int(y[-1])+1+padding))
        boxes.append(box)
        crops.append(image.convert('L').crop(box))
    return boxes, crops, projection


def recognize_crops(crops):
    predictions = []
    for start in range(0, len(crops), CONFIG['batch_size']):
        arrays = np.stack([prepare_image(im) for im in crops[start:start+CONFIG['batch_size']]])
        inputs = torch.from_numpy(arrays.copy()).float().unsqueeze(1).div_(255).to(DEVICE)
        with torch.inference_mode():
            probs = model(inputs).float().softmax(1)
            values, indices = probs.topk(5, dim=1)
        for scores, ids in zip(values.cpu().tolist(), indices.cpu().tolist()):
            predictions.append({'character': classes[ids[0]], 'score': scores[0],
                                'top5': [classes[i] for i in ids], 'top5_scores': scores})
    return predictions


def edit_counts(reference, hypothesis):
    """Levenshtein S/D/I counts; reference and prediction are never normalized or stripped."""
    m, n = len(reference), len(hypothesis)
    cost = np.zeros((m+1, n+1), dtype=np.int32)
    cost[:, 0] = np.arange(m+1)
    cost[0, :] = np.arange(n+1)
    for i in range(1, m+1):
        for j in range(1, n+1):
            cost[i,j] = min(cost[i-1,j]+1, cost[i,j-1]+1,
                            cost[i-1,j-1]+(reference[i-1] != hypothesis[j-1]))
    i,j=m,n
    s=d=ins=0
    while i or j:
        if i and j and reference[i-1] == hypothesis[j-1] and cost[i,j] == cost[i-1,j-1]:
            i-=1; j-=1
        elif i and j and cost[i,j] == cost[i-1,j-1]+1:
            s+=1; i-=1; j-=1
        elif i and cost[i,j] == cost[i-1,j]+1:
            d+=1; i-=1
        else:
            ins+=1; j-=1
    return {'substitutions':s, 'deletions':d, 'insertions':ins, 'edits':s+d+ins,
            'reference_characters':m, 'cer':(s+d+ins)/m if m else None}

# Preserve the exact 02 implementation as method A.
segment_line_blank = segment_line
from scipy import ndimage

def segment_line_width_dp(image, threshold=200, min_gap=2, padding=2):
    """Image-only geometry. No transcription, label count or CNN scores."""
    gray=np.asarray(image.convert('L'))
    mask=gray<threshold
    projection=mask.sum(axis=0)
    ink=np.flatnonzero(projection)
    if not len(ink): return [],[],projection
    left,right=int(ink[0]),int(ink[-1])+1
    local=mask[:,left:right]
    occupied_y=np.flatnonzero(local.any(axis=1))
    content_height=int(occupied_y[-1]-occupied_y[0]+1)
    labels,_=ndimage.label(local,structure=np.ones((3,3)))
    heights=[]
    for sl in ndimage.find_objects(labels):
        if sl is None: continue
        h=sl[0].stop-sl[0].start;w=sl[1].stop-sl[1].start
        if h>=0.45*content_height and w>=2: heights.append(h)
    target=max(4.0,float(np.median(heights) if heights else content_height)
               *DP_CONFIG['character_width_to_component_height'])
    p=projection[left:right].astype(float)
    smooth=np.convolve(p,np.ones(3)/3,mode='same')
    # Boundaries x are between columns x-1 and x; average their ink for cut cost.
    cut_ink=np.zeros(len(p)+1)
    cut_ink[1:-1]=(smooth[:-1]+smooth[1:])/2
    cut_scale=max(1.0,float(np.percentile(p[p>0],90)))
    candidates={0,len(p)}
    occupied=np.flatnonzero(p>0)
    for a,b in zip(occupied[:-1],occupied[1:]):
        if b-a-1>=min_gap:candidates.add(int((a+b+1)//2))
    step=max(2,int(round(target*DP_CONFIG['candidate_step_ratio'])))
    for start in range(1,len(p),step):
        end=min(len(p),start+step)
        if start<end:candidates.add(start+int(np.argmin(cut_ink[start:end])))
    xs=np.array(sorted(candidates),dtype=int)
    prefix=np.r_[0,np.cumsum(p)]
    costs=np.full(len(xs),np.inf);previous=np.full(len(xs),-1,dtype=int)
    costs[0]=0
    for j in range(1,len(xs)):
        widths=xs[j]-xs[:j]
        ratios=widths/target
        eligible=(ratios>=DP_CONFIG['minimum_width_ratio']) & (ratios<=DP_CONFIG['maximum_width_ratio'])
        if j==len(xs)-1 and len(p)<target*DP_CONFIG['minimum_width_ratio']:
            eligible[0]=True
        eligible &= prefix[xs[j]]-prefix[xs[:j]]>0
        indices=np.flatnonzero(eligible & np.isfinite(costs[:j]))
        if not len(indices): continue
        values=(costs[indices]+DP_CONFIG['width_penalty']*(ratios[indices]-1)**2
                +DP_CONFIG['per_segment_cost'])
        if j<len(xs)-1:
            values+=DP_CONFIG['cut_ink_penalty']*(cut_ink[xs[j]]/cut_scale)**1.5
        best=int(np.argmin(values))
        costs[j]=values[best];previous[j]=indices[best]
    if previous[-1]<0:
        return segment_line_blank(image,threshold,min_gap,padding)
    cuts=[len(p)];j=len(xs)-1
    while j>0:
        j=int(previous[j]);cuts.append(int(xs[j]))
    cuts=sorted(cuts)
    boxes=[];crops=[];height,width=gray.shape
    for a,b in zip(cuts[:-1],cuts[1:]):
        yy,xx=np.nonzero(local[:,a:b])
        if not len(xx): continue
        box=(max(0,left+a+int(xx.min())-padding),max(0,int(yy.min())-padding),
             min(width,left+a+int(xx.max())+1+padding),min(height,int(yy.max())+1+padding))
        boxes.append(box);crops.append(image.convert('L').crop(box))
    return boxes,crops,projection



def search_lattice(node_count, edges):
    """Exact additive-cost search on an already-pruned acyclic candidate graph."""
    incoming=[[] for _ in range(node_count)]
    for k,edge in enumerate(edges):
        assert 0<=edge['start']<edge['end']<node_count
        incoming[edge['end']].append(k)
    best=np.full(node_count,np.inf);back=np.full(node_count,-1,dtype=int);best[0]=0
    for end in range(1,node_count):
        for k in incoming[end]:
            edge=edges[k];value=best[edge['start']]+edge['cost']
            if value<best[end]:best[end]=value;back[end]=k
    if not np.isfinite(best[-1]):return None,None
    path=[];node=node_count-1
    while node:
        k=int(back[node]);path.append(k);node=edges[k]['start']
    return list(reversed(path)),float(best[-1])
def build_candidate_graph(image, threshold=200, min_gap=2, padding=2, scale_override=None):
    """Only image pixels enter candidate generation/scoring; labels are never consulted."""
    gray=np.asarray(image.convert('L'));mask=gray<threshold
    projection=mask.sum(axis=0);ink=np.flatnonzero(projection)
    graph_info={'candidate_nodes':0,'candidate_characters':0,'fallback':False}
    if not len(ink):return 1, [], [], {'blank':True, 'fallback':False}
    left,right=int(ink[0]),int(ink[-1])+1
    local=mask[:,left:right];yy=np.flatnonzero(local.any(axis=1))
    height=int(yy[-1]-yy[0]+1)
    labels,_=ndimage.label(local,structure=np.ones((3,3)))
    component_heights=[]
    for sl in ndimage.find_objects(labels):
        if sl is None:continue
        h=sl[0].stop-sl[0].start;w=sl[1].stop-sl[1].start
        if h>=0.45*height and w>=2:component_heights.append(h)
    legacy_glyph_height=float(np.median(component_heights) if component_heights else height)
    glyph_height=float(scale_override) if scale_override is not None else legacy_glyph_height
    target=max(4.0,glyph_height*DP_CONFIG['character_width_to_component_height'])
    p=projection[left:right].astype(float)
    kernel_size=min(3,len(p))
    smooth=np.convolve(p,np.ones(kernel_size)/kernel_size,mode='same')
    cut=np.zeros(len(p)+1);cut[1:-1]=(smooth[:-1]+smooth[1:])/2
    scale=max(1.0,float(np.percentile(p[p>0],90)))
    candidates={0,len(p)};occupied=np.flatnonzero(p>0)
    for a,b in zip(occupied[:-1],occupied[1:]):
        if b-a-1>=min_gap:candidates.add(int((a+b+1)//2))
    step=max(2,int(round(target*LATTICE_CONFIG['candidate_step_ratio'])))
    for start in range(1,len(p),step):
        end=min(len(p),start+step)
        if start<end:candidates.add(start+int(np.argmin(cut[start:end])))
    xs=np.array(sorted(candidates),dtype=int)
    prefix=np.r_[0,np.cumsum(p)]
    edges=[];crops=[]
    for j in range(1,len(xs)):
        options=[]
        for i in range(j-1,-1,-1):
            ratio=(xs[j]-xs[i])/target
            if ratio>LATTICE_CONFIG['max_width_ratio']:break
            if ratio<LATTICE_CONFIG['min_width_ratio'] and not (i==0 and j==len(xs)-1):continue
            if prefix[xs[j]]==prefix[xs[i]]:continue
            y,x=np.nonzero(local[:,xs[i]:xs[j]])
            if not len(x):continue
            raw=(left+int(xs[i])+int(x.min()),int(y.min()),
                 left+int(xs[i])+int(x.max())+1,int(y.max())+1)
            box=(max(0,raw[0]-padding),max(0,raw[1]-padding),
                 min(gray.shape[1],raw[2]+padding),min(gray.shape[0],raw[3]+padding))
            geometry=(LATTICE_CONFIG['width_weight']*(ratio-1)**2
                      +LATTICE_CONFIG['glyph_height_weight']*((raw[3]-raw[1])/glyph_height-1)**2)
            if j<len(xs)-1:
                geometry+=LATTICE_CONFIG['cut_ink_weight']*(cut[xs[j]]/scale)**1.5
            options.append((float(geometry),i,box))
        for geometry,i,box in sorted(options)[:LATTICE_CONFIG['max_incoming_per_node']]:
            edges.append({'start':int(i),'end':j,'box':box,'geometry_cost':geometry, 'cut_cost':float(LATTICE_CONFIG['cut_ink_weight']*(cut[xs[j]]/scale)**1.5 if j<len(xs)-1 else 0.)})
            crops.append(image.convert('L').crop(box))
    predictions=recognize_crops(crops)
    for edge,prediction in zip(edges,predictions):
        edge['prediction']=prediction
        edge['cost']=(edge['geometry_cost'] + LATTICE_CONFIG['recognition_weight']*
                      -float(np.log(max(LATTICE_CONFIG['probability_floor'],prediction['score'])))
                      +LATTICE_CONFIG['per_character_cost'])
    path,_ = search_lattice(len(xs),edges)
    fallback = path is None
    if fallback:
        # Same fallback for ALL decoders; do not invent a different candidate graph.
        boxes,fallback_crops,_ = segment_line_width_dp(image,threshold,min_gap,padding)
        predictions = recognize_crops(fallback_crops)
        edges = []
        for k,(box,prediction) in enumerate(zip(boxes,predictions)):
            edges.append({'start':k,'end':k+1,'box':box,'prediction':prediction,
                          'geometry_cost':0.0,'cost':-float(np.log(max(1e-6,prediction['score'])) )})
        node_count = len(edges)+1
    else:
        node_count = len(xs)
    return node_count,edges,crops,{'blank':False,'fallback':fallback,
           'candidate_nodes':len(xs),'candidate_edges':len(edges),'estimated_character_width':target,
           'estimated_glyph_height':glyph_height,'legacy_glyph_height':legacy_glyph_height,
           'cnn_crops_evaluated':len(crops)+(len(fallback_crops) if fallback else 0),
           'height_estimation_fallback':not bool(component_heights),'scale_override':scale_override}
def decode_graph(node_count, edges, language_model, lm_weight, beam_width=None, length_bonus=0.0):
    if node_count == 1:
        return {'text':'','boxes':[],'characters':[],'edge_ids':[], 'cost':0.0}
    incoming = [[] for _ in range(node_count)]
    for k,e in enumerate(edges):
        assert 0 <= e['start'] < e['end'] < node_count
        incoming[e['end']].append(k)
    # State is (cost, history, previous_state, edge_id, chosen_character, raw_CNN_score).
    states = [[] for _ in range(node_count)]
    states[0] = [(0.0,(BOS,BOS),None,None,None,None)]
    for end in range(1,node_count):
        merged = {}
        for k in incoming[end]:
            e = edges[k]; p = e['prediction']
            # Exact original fallback output is shared by all methods.
            options = list(zip(p['top5'],p['top5_scores']))[:LM_CONFIG['top_k']]
            if e.get('force_top1'): options = options[:1]
            for prev in states[e['start']]:
                for c,prob in options:
                    history = (prev[1][-1],c)
                    cost = (prev[0]+e['geometry_cost']+LATTICE_CONFIG['per_character_cost']-length_bonus
                            -LATTICE_CONFIG['recognition_weight']*float(np.log(max(LATTICE_CONFIG['probability_floor'],prob))))
                    if lm_weight:
                        cost += lm_weight*language_model.nll(prev[1],c)
                        if end == node_count-1: cost += lm_weight*language_model.nll(history,EOS)
                    candidate = (cost,history,prev,k,c,float(prob))
                    if history not in merged or cost < merged[history][0]: merged[history] = candidate
        states[end] = sorted(merged.values(),key=lambda s:s[0])[:beam_width] if beam_width else sorted(merged.values(),key=lambda s:s[0])
    if not states[-1]: raise RuntimeError('Unreachable graph after shared fallback')
    best = min(states[-1],key=lambda s:s[0]); cost = float(best[0]); selected=[]
    while best[2] is not None:
        selected.append(best); best=best[2]
    selected.reverse()
    return {'text':''.join(s[4] for s in selected), 'boxes':[edges[s[3]]['box'] for s in selected],
            'edge_ids':[s[3] for s in selected], 'cost':cost,
            'characters':[{'character':s[4], 'score':s[5],
                           'cnn_top1':edges[s[3]]['prediction']['character'],
                           'top5':edges[s[3]]['prediction']['top5']} for s in selected]}

def original_decode(node_count, edges):
    path,cost = search_lattice(node_count,edges)
    if path is None: raise RuntimeError('Unreachable graph')
    return {'text':''.join(edges[k]['prediction']['character'] for k in path),
            'boxes':[edges[k]['box'] for k in path], 'edge_ids':path,'cost':float(cost),
            'characters':[edges[k]['prediction'] for k in path]}

def toy_edge(a,b,chars,probs):
    return {'start':a,'end':b,'box':(a,0,b,1),'geometry_cost':0.0,
            'prediction':{'character':chars[0],'score':probs[0],'top5':chars,'top5_scores':probs},
            'cost':-np.log(probs[0])+LATTICE_CONFIG['per_character_cost']}
"""Image-only symbol candidates and character-conditional geometry for 04h.

Executed in the notebook namespace after the frozen 04e graph functions.
"""
SYMBOL_CONFIG = {'minimum_span_ratio': .025, 'component_minimum_area': 2,
                 'extra_small_incoming': 4, 'small_maximum_width_ratio': .90,
                 'small_maximum_height_ratio': 1.15,
                 'maximum_component_boundaries_per_height': 12}


def geometry_for_character(edge, character):
    if not edge.get('symbol_geometry'):
        return edge['geometry_cost']
    group = char_group(character)
    width, height = edge['width_ratio'], edge['height_ratio']
    if group == 'Han':
        shape = LATTICE_CONFIG['width_weight']*(width-1)**2 + LATTICE_CONFIG['glyph_height_weight']*(height-1)**2
    elif group in ('digit', 'Latin'):
        # Allow thin '1' and 'l'; do not make a hard type-routing decision.
        shape = .5*max(0., .12-width, width-1.25)**2 + .5*(height-.90)**2
    else:
        # Punctuation may be a tiny dot or several vertically separated components.
        shape = .5*max(0., width-1.30)**2 + .5*max(0., height-1.15)**2
    return float(shape + edge['cut_cost'])


def build_symbol_graph(image, threshold=200, min_gap=2, padding=2, scale_override=None):
    gray = np.asarray(image.convert('L')); mask = gray < threshold
    projection = mask.sum(axis=0); ink = np.flatnonzero(projection)
    if not len(ink):
        return 1, [], [], {'blank': True, 'fallback': False, 'cnn_crops_evaluated': 0}
    left, right = int(ink[0]), int(ink[-1])+1
    local = mask[:, left:right]
    occupied_y = np.flatnonzero(local.any(axis=1)); line_height = int(occupied_y[-1]-occupied_y[0]+1)
    labels, _ = ndimage.label(local, structure=np.ones((3, 3)))
    areas = np.bincount(labels.ravel())
    components = []
    for k, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is not None:
            components.append((sl[1].start, sl[1].stop, sl[0].start, sl[0].stop, int(areas[k])))
    qualified = [b-a for x0,x1,a,b,area in components if b-a >= .45*line_height and x1-x0 >= 2]
    legacy_height = float(np.median(qualified) if qualified else line_height)
    glyph_height = max(4., float(scale_override) if scale_override is not None else legacy_height)
    target = max(4., glyph_height*DP_CONFIG['character_width_to_component_height'])
    p = projection[left:right].astype(float)
    smooth = np.convolve(p, np.ones(min(3, len(p)))/min(3, len(p)), mode='same')
    cut = np.zeros(len(p)+1); cut[1:-1] = (smooth[:-1]+smooth[1:])/2
    cut_scale = max(1., float(np.percentile(p[p > 0], 90)))
    candidates = {0, len(p)}
    for a,b in zip(ink[:-1]-left, ink[1:]-left):
        if b-a-1 >= min_gap:
            candidates.add(int((a+b+1)//2))
    step = max(2, int(round(target*LATTICE_CONFIG['candidate_step_ratio'])))
    for start in range(1, len(p), step):
        end = min(len(p), start+step)
        candidates.add(start+int(np.argmin(cut[start:end])))
    # Keep CC boundaries around dots/strokes; same-x components naturally form a ':' candidate.
    # A deterministic image-width budget bounds crowded/noisy lines. No transcript counts.
    boundaries = []
    for x0,x1,y0,y1,area in components:
        if area >= SYMBOL_CONFIG['component_minimum_area']:
            boundaries.extend([x0, x1])
    budget = max(24, int(np.ceil(len(p)/glyph_height))*SYMBOL_CONFIG['maximum_component_boundaries_per_height'])
    unique_boundaries = sorted(set(boundaries))
    if len(unique_boundaries) > budget:
        unique_boundaries = [unique_boundaries[i] for i in np.linspace(0, len(unique_boundaries)-1, budget, dtype=int)]
    candidates.update(unique_boundaries)
    xs = np.asarray(sorted(candidates), dtype=int)
    prefix = np.r_[0, np.cumsum(p)]
    edges, crops = [], []
    for j in range(1, len(xs)):
        options = []
        for i in range(j-1, -1, -1):
            span_ratio = (xs[j]-xs[i])/target
            if span_ratio > LATTICE_CONFIG['max_width_ratio']:
                break
            if span_ratio < SYMBOL_CONFIG['minimum_span_ratio'] and not (i == 0 and j == len(xs)-1):
                continue
            if prefix[xs[j]] == prefix[xs[i]]:
                continue
            y,x = np.nonzero(local[:,xs[i]:xs[j]])
            raw = (left+int(xs[i])+int(x.min()), int(y.min()), left+int(xs[i])+int(x.max())+1, int(y.max())+1)
            box = (max(0, raw[0]-padding), max(0, raw[1]-padding), min(gray.shape[1], raw[2]+padding), min(gray.shape[0], raw[3]+padding))
            cut_cost = LATTICE_CONFIG['cut_ink_weight']*(cut[xs[j]]/cut_scale)**1.5 if j < len(xs)-1 else 0.
            edge = {'start': int(i), 'end': j, 'box': box, 'symbol_geometry': True,
                    'width_ratio': span_ratio, 'height_ratio': (raw[3]-raw[1])/glyph_height,
                    'cut_cost': float(cut_cost), 'relative_y_center': ((raw[1]+raw[3])/2-occupied_y[0])/glyph_height}
            edge['geometry_cost'] = geometry_for_character(edge, '中')
            small = ((raw[2]-raw[0])/target <= SYMBOL_CONFIG['small_maximum_width_ratio']
                     and edge['height_ratio'] <= SYMBOL_CONFIG['small_maximum_height_ratio'])
            options.append((edge, small))
        ordinary = [e for e,small in options if e['width_ratio'] >= LATTICE_CONFIG['min_width_ratio']]
        keep = sorted(ordinary, key=lambda e: (e['geometry_cost'], e['start']))[:LATTICE_CONFIG['max_incoming_per_node']]
        chosen = {e['start'] for e in keep}
        extra = sorted([e for e,small in options if small and e['start'] not in chosen],
                       key=lambda e: (e['cut_cost'], e['width_ratio'], e['start']))[:SYMBOL_CONFIG['extra_small_incoming']]
        for e in keep + extra:
            edges.append(e); crops.append(image.convert('L').crop(e['box']))
    predictions = recognize_crops(crops)
    for edge, prediction in zip(edges, predictions):
        edge['prediction'] = prediction
        edge['cost'] = (geometry_for_character(edge, prediction['character']) + LATTICE_CONFIG['per_character_cost']
                        -float(np.log(max(LATTICE_CONFIG['probability_floor'], prediction['score']))))
    path, _ = search_lattice(len(xs), edges)
    fallback = path is None
    evaluated = len(crops)
    if fallback:
        boxes, fallback_crops, _ = segment_line_blank(image, threshold, min_gap, padding)
        evaluated += len(fallback_crops)
        edges = []
        for k,(box,prediction) in enumerate(zip(boxes, recognize_crops(fallback_crops))):
            edges.append({'start': k, 'end': k+1, 'box': box, 'geometry_cost': 0., 'prediction': prediction})
        nodes = len(edges)+1
    else:
        nodes = len(xs)
    return nodes, edges, crops, {'blank': False, 'fallback': fallback, 'candidate_nodes': nodes,
        'candidate_edges': len(edges), 'estimated_glyph_height': glyph_height,
        'cnn_crops_evaluated': evaluated, 'symbol_candidate_rules': SYMBOL_CONFIG}


def decode_symbol_graph(node_count, edges, language_model, lm_weight, beam_width=32, length_bonus=0.):
    if node_count == 1:
        return {'text': '', 'boxes': [], 'characters': [], 'edge_ids': [], 'cost': 0.}
    incoming = [[] for _ in range(node_count)]
    for k,e in enumerate(edges):
        assert 0 <= e['start'] < e['end'] < node_count
        incoming[e['end']].append(k)
    states = [[] for _ in range(node_count)]
    states[0] = [(0., (BOS, BOS), None, None, None, None)]
    for end in range(1, node_count):
        merged = {}
        for k in incoming[end]:
            e = edges[k]
            for prev in states[e['start']]:
                for c,prob in zip(e['prediction']['top5'][:5], e['prediction']['top5_scores'][:5]):
                    history = (prev[1][-1], c)
                    cost = (prev[0] + geometry_for_character(e, c) + LATTICE_CONFIG['per_character_cost'] - length_bonus
                            -LATTICE_CONFIG['recognition_weight']*float(np.log(max(LATTICE_CONFIG['probability_floor'], prob))))
                    if lm_weight:
                        cost += lm_weight*language_model.nll(prev[1], c)
                        if end == node_count-1:
                            cost += lm_weight*language_model.nll(history, EOS)
                    candidate = (cost, history, prev, k, c, float(prob))
                    if history not in merged or cost < merged[history][0]:
                        merged[history] = candidate
        states[end] = sorted(merged.values(), key=lambda s:s[0])[:beam_width] if beam_width else sorted(merged.values(), key=lambda s:s[0])
    if not states[-1]:
        raise RuntimeError('Unreachable symbol candidate graph')
    best = min(states[-1], key=lambda s:s[0]); cost = float(best[0]); selected = []
    while best[2] is not None:
        selected.append(best); best = best[2]
    selected.reverse()
    return {'text': ''.join(s[4] for s in selected), 'boxes': [edges[s[3]]['box'] for s in selected],
            'edge_ids': [s[3] for s in selected], 'cost': cost,
            'characters': [{'character': s[4], 'score': s[5], 'cnn_top1': edges[s[3]]['prediction']['character'],
                            'top5': edges[s[3]]['prediction']['top5']} for s in selected]}
BOS, EOS, UNK = '<s>', '</s>', '<unk>'
class CharacterNGramLM:
    def __init__(self, texts, cnn_classes, config):
        self.config = dict(config)
        self.vocab = set(cnn_classes) | set(''.join(texts)) | {EOS, UNK}
        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        self.ctx1, self.ctx2 = Counter(), Counter()
        for text in texts:
            history = (BOS, BOS)
            for c in list(text)+[EOS]:
                self.uni[c] += 1
                self.bi[history[-1],c] += 1
                self.tri[history[0],history[1],c] += 1
                self.ctx1[history[-1]] += 1
                self.ctx2[history] += 1
                history = (history[-1],c)
        self.total = sum(self.uni.values())
        assert self.total > 0
    @lru_cache(maxsize=200000)
    def probability(self, a, b, c):
        a = a if a in self.vocab or a==BOS else UNK
        b = b if b in self.vocab or b==BOS else UNK
        c = c if c in self.vocab else UNK
        cfg = self.config
        p1 = (self.uni[c]+cfg['unigram_alpha'])/(self.total+cfg['unigram_alpha']*len(self.vocab))
        p2 = (self.bi[b,c]+cfg['bigram_strength']*p1)/(self.ctx1[b]+cfg['bigram_strength'])
        p3 = (self.tri[a,b,c]+cfg['trigram_strength']*p2)/(self.ctx2[a,b]+cfg['trigram_strength'])
        w1,w2,w3 = cfg['interpolation']
        return w1*p1+w2*p2+w3*p3
    def nll(self, history, c):
        return -float(np.log(self.probability(*history,c)))



"""04j: bounded confidence/geometry/proxy-validity ablation over frozen CNNs.

Training transcript matches are weak labels, never measured character boxes.
The validity output is a synthetic-proxy score, not a calibrated probability
that a real crop is a complete character. All penalties are soft and capped.
"""
import copy
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image


def make_settings():
    settings = [{'name': 'B_frozen', 'graph': 'old', 'temperature': 1., 'geometry': 0., 'validity': 0.},
                {'name': 'D_symbols_fixed', 'graph': 'symbols', 'temperature': 1., 'geometry': 0., 'validity': 0.}]
    for graph in ['old', 'symbols']:
        for name, temperature, geometry, validity in [
                ('confidence_cold', .85, 0., 0.), ('confidence_warm', 1.15, 0., 0.),
                ('geometry', 1., .5, 0.), ('validity', 1., 0., .5),
                ('combined_cold', .85, .5, .5), ('combined_warm', 1.15, .5, .5)]:
            settings.append(dict(name=f'{graph}_{name}', graph=graph, temperature=temperature,
                                 geometry=geometry, validity=validity))
    return settings


@torch.inference_mode()
def score_crops_j(crops):
    """Full-class softmax for each temperature; never renormalize the Top-5."""
    predictions = []
    for start in range(0, len(crops), CONFIG['batch_size']):
        arrays = np.stack([prepare_image(im) for im in crops[start:start+CONFIG['batch_size']]])
        inputs = torch.from_numpy(arrays.copy()).float().unsqueeze(1).div_(255).to(DEVICE)
        features = new_model.classifier[:-1](new_model.features(inputs))
        logits = new_model.classifier[-1](features).float()
        top_values, ids = logits.topk(5, dim=1)
        scores = {str(t): (top_values/t-(logits/t).logsumexp(1)[:, None]).exp().cpu().tolist()
                  for t in [1., .85, 1.15]}
        visual = None
        if VALIDITY_STATE is not None:
            mean = torch.as_tensor(VALIDITY_STATE['mean'][:512], device=DEVICE)
            scale = torch.as_tensor(VALIDITY_STATE['scale'][:512], device=DEVICE)
            weight = torch.as_tensor(VALIDITY_STATE['weight'][:512], device=DEVICE)
            visual = (((features-mean)/scale)*weight).sum(1).cpu().tolist()
        features_cpu = features.cpu().tolist() if COLLECT_FEATURES else None
        for k, indices in enumerate(ids.cpu().tolist()):
            chars = [expanded_classes[i] for i in indices]
            prediction = {'character': chars[0], 'score': scores['1.0'][k][0], 'top5': chars,
                          'top5_scores': scores['1.0'][k], 'temperature_scores': {t: s[k] for t, s in scores.items()}}
            if features_cpu is not None:
                prediction['_feature'] = features_cpu[k]
            if visual is not None:
                prediction['validity_visual_logit'] = visual[k]
            predictions.append(prediction)
    return predictions


def crop_geometry(image, box, glyph_height, threshold=200):
    """Pixel-only descriptors retaining position in the original line."""
    gray = np.asarray(image.convert('L')); mask = gray < threshold
    x0, y0, x1, y1 = map(int, box)
    yy, xx = np.nonzero(mask[y0:y1, x0:x1])
    if not len(xx):
        return [0., 0., 0., 0., 0.]
    h = max(4., float(glyph_height)); width = int(xx.max()-xx.min()+1); height = int(yy.max()-yy.min()+1)
    occupied = np.flatnonzero(mask.any(axis=1)); center = (occupied[0]+occupied[-1])/2 if len(occupied) else gray.shape[0]/2
    # Position uses the entire line as an image-only reference, never SCUT's synthetic origin.
    relative_y = (y0+(yy.min()+yy.max())/2-center)/h
    right = min(gray.shape[1]-1, max(0, x1-CONFIG['crop_padding']))
    crossing = float(mask[:, right].sum())/h
    density = len(xx)/max(1, width*height)
    return [float(np.log(max(.02, width/h))), float(np.log(max(.02, height/h))),
            float(relative_y), min(3., crossing), float(density)]


def annotate_geometry(image, graph):
    info = graph['info']; h = info.get('estimated_glyph_height')
    if h is None:
        scale = estimate_local_scale(image, CONFIG['foreground_threshold'])
        h = scale.get('legacy_glyph_height') or max(4., image.height)
    for edge in graph['edges']:
        edge['geometry_features'] = crop_geometry(image, edge['box'], h, CONFIG['foreground_threshold'])
    return graph


def build_bundle_j(image, graph_kind):
    scale = estimate_local_scale(image, CONFIG['foreground_threshold'])
    heights = scale.get('glyph_height_hypotheses', []) if scale.get('changed') else [None]
    builder = build_symbol_graph if graph_kind == 'symbols' else build_candidate_graph
    graphs = []
    for height in heights or [None]:
        n, edges, _, info = builder(image, CONFIG['foreground_threshold'], CONFIG['minimum_blank_columns'],
                                    CONFIG['crop_padding'], height)
        graphs.append(annotate_geometry(image, {'node_count': n, 'edges': edges, 'info': info}))
    return {'scale': scale, 'graphs': graphs, 'graph_kind': graph_kind}


def decode_original_j(bundle):
    decoder = decode_symbol_graph if bundle['graph_kind'] == 'symbols' else decode_graph
    options = []
    for index, graph in enumerate(bundle['graphs']):
        p = decoder(graph['node_count'], graph['edges'], new_lm, FIXED_DECODE['lm_weight'],
                    FIXED_DECODE['beam_width'], FIXED_DECODE['length_bonus'])
        p['variant_index'] = index; options.append(p)
    return min(options, key=lambda p: p['cost'])


def fit_geometry_model(examples):
    """Robust character/group statistics from training-only weak alignments."""
    groups = defaultdict(list); characters = defaultdict(list)
    for item in examples:
        groups[char_group(item['character'])].append(item['geometry'][:3])
        characters[item['character']].append(item['geometry'][:3])
    def summarize(values):
        values = np.asarray(values, dtype=np.float64)
        median = np.median(values, axis=0)
        scale = np.maximum(1.4826*np.median(np.abs(values-median), axis=0), [.3, .3, .18])
        return {'center': median.tolist(), 'scale': scale.tolist(), 'n': len(values)}
    return {'groups': {k: summarize(v) for k, v in groups.items() if len(v) >= 8},
            'characters': {k: summarize(v) for k, v in characters.items() if len(v) >= 12},
            'source': 'training-writer automatic transcript matches; weak geometry labels',
            'fallback': 'original geometry when statistics absent; no fabricated symbol positions'}


def geometry_penalty_j(edge, character, stats):
    original = geometry_for_character(edge, character) if edge.get('symbol_geometry') else edge['geometry_cost']
    stat = stats['characters'].get(character) or stats['groups'].get(char_group(character))
    if stat is None:
        return float(original)
    values = np.asarray(edge['geometry_features'][:3])
    z = (values-np.asarray(stat['center']))/np.asarray(stat['scale'])
    learned_shape = float(np.minimum(z*z, 4.).mean())
    # Preserve the original cut penalty. Replace shape only, not every geometric cue.
    cut = edge.get('cut_cost', min(original, LATTICE_CONFIG['cut_ink_weight']*edge['geometry_features'][3]**1.5))
    return float(cut+learned_shape)


def validity_penalty_j(edge, state):
    if state is None:
        return 0.
    geom = np.asarray(edge['geometry_features'], dtype=np.float32)
    weights = np.asarray(state['weight'][512:]); mean = np.asarray(state['mean'][512:]); scale = np.asarray(state['scale'][512:])
    logit = edge['prediction']['validity_visual_logit']+float(((geom-mean)/scale*weights).sum())+state['bias']
    # Capping prevents one proxy model from removing real rare/small symbols.
    return min(3., float(np.logaddexp(0., -logit)))


def decode_scored_graph_j(graph, setting):
    n = graph['node_count']; edges = graph['edges']
    if n == 1:
        return {'text': '', 'boxes': [], 'characters': [], 'edge_ids': [], 'cost': 0.}
    incoming = [[] for _ in range(n)]; prepared = []
    for k, edge in enumerate(edges):
        incoming[edge['end']].append(k)
        prediction = edge['prediction']; probabilities = prediction['temperature_scores'][str(setting['temperature'])]
        choices = list(zip(prediction['top5'], probabilities))[:1 if edge.get('force_top1') else 5]
        validity = validity_penalty_j(edge, VALIDITY_STATE) if setting['validity'] else 0.
        options = []
        for c, probability in choices:
            original = geometry_for_character(edge, c) if edge.get('symbol_geometry') else edge['geometry_cost']
            geometry = ((1-setting['geometry'])*original+setting['geometry']*geometry_penalty_j(edge, c, GEOMETRY_MODEL))
            score = (geometry+setting['validity']*validity+LATTICE_CONFIG['per_character_cost']-FIXED_DECODE['length_bonus']
                     -LATTICE_CONFIG['recognition_weight']*math.log(max(LATTICE_CONFIG['probability_floor'], probability)))
            options.append((c, float(probability), score))
        prepared.append(options)
    states = [[] for _ in range(n)]; states[0] = [(0., (BOS, BOS), None, None, None, None)]
    for end in range(1, n):
        merged = {}
        for k in incoming[end]:
            edge = edges[k]
            for prev in states[edge['start']]:
                for c, probability, edge_cost in prepared[k]:
                    history = (prev[1][-1], c)
                    cost = prev[0]+edge_cost+FIXED_DECODE['lm_weight']*new_lm.nll(prev[1], c)
                    if end == n-1:
                        cost += FIXED_DECODE['lm_weight']*new_lm.nll(history, EOS)
                    if history not in merged or cost < merged[history][0]:
                        merged[history] = (cost, history, prev, k, c, probability)
        states[end] = sorted(merged.values(), key=lambda s: s[0])[:FIXED_DECODE['beam_width']]
    if not states[-1]:
        raise RuntimeError('Scored graph unreachable')
    best = states[-1][0]; cost = float(best[0]); selected = []
    while best[2] is not None:
        selected.append(best); best = best[2]
    selected.reverse()
    return {'text': ''.join(s[4] for s in selected), 'boxes': [edges[s[3]]['box'] for s in selected],
            'edge_ids': [s[3] for s in selected], 'cost': cost,
            'characters': [{'character': s[4], 'score': s[5], 'cnn_top1': edges[s[3]]['prediction']['character'],
                            'top5': edges[s[3]]['prediction']['top5']} for s in selected]}


def predict_setting_j(bundle, setting):
    if setting['temperature'] == 1. and not setting['geometry'] and not setting['validity']:
        return decode_original_j(bundle)
    options = []
    for index, graph in enumerate(bundle['graphs']):
        prediction = decode_scored_graph_j(graph, setting)
        prediction['variant_index'] = index; options.append(prediction)
    return min(options, key=lambda p: p['cost'])


def select_training_lines_j(train_rows, count):
    by_writer = defaultdict(list)
    for row in train_rows:
        if row['text'] and not row['invalid_label_indices']:
            by_writer[row['writer']].append(row)
    ranked = {w: sorted(rs, key=lambda r: signed(['04j-training-only', r['id']])) for w, rs in by_writer.items()}
    writer_order = sorted(ranked, key=lambda w: signed(['04j-writer', w]))
    pool = []
    for index in range(max(map(len, ranked.values()))):
        for writer in writer_order:
            if index < len(ranked[writer]):
                pool.append(ranked[writer][index])
                if len(pool) >= count:
                    return pool
    return pool


def mine_training_examples_j(selected_rows):
    """Only training writers. Ordinary prediction matches, not an oracle path."""
    global COLLECT_FEATURES
    COLLECT_FEATURES = True
    examples = []; positives = []; receipts = []
    try:
        for index, row in enumerate(selected_rows):
            assert row['split'] == 'train' and row['writer'] in writers['train']
            assert row['writer'] not in tuning_writers | diagnostic_writers
            image = image_line(row).image(); bundle = build_bundle_j(image, 'old')
            prediction = decode_original_j(bundle); graph = bundle['graphs'][prediction['variant_index']]
            used = 0
            for operation in align_edits(row['text'], prediction['text']):
                if operation['operation'] != 'match':
                    continue
                pi = operation['prediction_index']; c = operation['reference_character']
                edge = graph['edges'][prediction['edge_ids'][pi]]; p = edge['prediction']
                if p['character'] != c or p['score'] < .90:
                    continue
                geometry = edge['geometry_features']
                examples.append({'character': c, 'geometry': geometry, 'row': row['id'], 'writer': row['writer']})
                positives.append({'image': image.crop(edge['box']), 'character': c, 'geometry': geometry,
                                  'feature': p['_feature'], 'source': row['id'], 'writer': row['writer']})
                used += 1
            receipts.append({'id': row['id'], 'writer': row['writer'], 'accepted_proxy_matches': used})
            if (index+1) % 16 == 0 or index == len(selected_rows)-1:
                print(f'Training-only proxy mining: {index+1}/{len(selected_rows)}, matched crops={len(positives)}', flush=True)
    finally:
        COLLECT_FEATURES = False
    assert positives, 'No reliable training proxies; do not train on development labels.'
    return examples, positives, receipts


def train_validity_j(positives, scut_records):
    """Fixed training recipe, synthetic negatives and actual small-symbol positives."""
    global COLLECT_FEATURES
    positive_vectors = [p['feature']+p['geometry'] for p in positives]
    images = []; image_geometry = []; labels = []; provenance = []
    # Same 04h trajectory split; only a fixed number per class from its training side.
    scut_train, _ = split_scut(scut_records, False)
    grouped = defaultdict(list)
    for record in scut_train:
        grouped[record['label']].append(record)
    per_class = 1 if SMOKE else 6
    for c in sorted(grouped):
        for record in sorted(grouped[c], key=lambda r: r['fingerprint'])[:per_class]:
            im = render_scut(record, 1)
            images.append(im); image_geometry.append(crop_geometry(im, (0, 0, im.width, im.height), 48.))
            labels.append(1.); provenance.append({'source': 'SCUT_TRAIN', 'fingerprint': record['fingerprint'], 'label': c})
    han = [p for p in positives if char_group(p['character']) == 'Han']
    assert len(han) >= 2, 'Not enough Han proxies for a validity experiment'
    for index, item in enumerate(han[:16 if SMOKE else 1000]):
        im = item['image']; h = max(4., im.height)
        # Deliberately severe truncation, not arbitrary radicals labeled as garbage.
        strip = im.crop((0, 0, max(2, int(im.width*.12)), im.height))
        other = han[(index+1) % len(han)]['image']
        merged = Image.new('L', (im.width+other.width, max(im.height, other.height)), 255)
        merged.paste(im, (0, 0)); merged.paste(other, (im.width, 0))
        for kind, synthetic in [('severe_strip', strip), ('two_character_merge', merged)]:
            if not (np.asarray(synthetic) < CONFIG['foreground_threshold']).any():
                continue
            images.append(synthetic)
            image_geometry.append(crop_geometry(synthetic, (0, 0, synthetic.width, synthetic.height), h))
            labels.append(0.); provenance.append({'source': item['source'], 'writer': item['writer'], 'synthetic': kind})
    COLLECT_FEATURES = True
    try:
        predictions = score_crops_j(images)
    finally:
        COLLECT_FEATURES = False
    extra = [p['_feature']+g for p, g in zip(predictions, image_geometry)]
    x = np.asarray(positive_vectors+extra, dtype=np.float32)
    y = np.asarray([1.]*len(positive_vectors)+labels, dtype=np.float32)
    mean = x.mean(0); scale = np.maximum(x.std(0), .1)
    z = torch.as_tensor((x-mean)/scale, device=DEVICE); target = torch.as_tensor(y, device=DEVICE)
    torch.manual_seed(2026); head = torch.nn.Linear(z.shape[1], 1).to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.01)
    # Balanced loss. No validation/test-based epoch choice or synthetic accuracy headline.
    weight = torch.where(target > .5, .5/max(1, int((y == 1).sum())), .5/max(1, int((y == 0).sum())))
    history = []
    for step in range(5 if SMOKE else 100):
        logits = head(z).squeeze(1)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')*weight).sum()
        assert torch.isfinite(loss)
        optimizer.zero_grad(); loss.backward(); optimizer.step(); history.append(float(loss.detach()))
    state = {'weight': head.weight.detach().cpu().flatten().tolist(), 'bias': float(head.bias.detach().cpu()[0]),
             'mean': mean.tolist(), 'scale': scale.tolist(), 'source': 'training matches + SCUT train + synthetic negatives',
             'positive_count': int((y == 1).sum()), 'negative_count': int((y == 0).sum()), 'fixed_steps': len(history),
             'interpretation': 'uncalibrated synthetic-proxy validity score; no measured real character completeness',
             'history': history}
    return state, provenance


def character_errors_j(records):
    counts = defaultdict(Counter)
    for record in records:
        if not record['included_in_primary_cer']:
            continue
        for op in align_edits(record['reference'], record['prediction']):
            c = op['reference_character'] if op['reference_character'] is not None else op['prediction_character']
            counts[char_group(c)][op['operation']] += 1
    return {group: dict(v) for group, v in counts.items()}


def paired_summary_j(baseline, candidate):
    b = {r['id']: r for r in baseline if r['included_in_primary_cer']}
    c = {r['id']: r for r in candidate if r['included_in_primary_cer']}
    assert b.keys() == c.keys()
    writers_delta = defaultdict(int); line_delta = []
    for key in b:
        delta = b[key]['edits']-c[key]['edits']; line_delta.append(delta); writers_delta[b[key]['writer']] += delta
    han_b = character_errors_j(baseline).get('Han', {}); han_c = character_errors_j(candidate).get('Han', {})
    return {'saved_edits': sum(line_delta), 'improved_lines': sum(d > 0 for d in line_delta),
            'worse_lines': sum(d < 0 for d in line_delta), 'improved_writers': sum(d > 0 for d in writers_delta.values()),
            'worse_writers': sum(d < 0 for d in writers_delta.values()),
            'writer_saved_edits': {str(writer): delta for writer, delta in writers_delta.items()},
            'Han_SD_change': sum(han_c.get(k, 0)-han_b.get(k, 0) for k in ['substitution', 'deletion'])}


def select_setting_j(settings, tuning_records):
    base = tuning_records['B_frozen']; baseline_edits = aggregate(base)['edits']
    ranked = []
    for spec in settings:
        records = tuning_records[spec['name']]; paired = paired_summary_j(base, records)
        ranked.append({'setting': spec, 'metrics': aggregate(records), 'paired_vs_B': paired})
    # Exact ties favor the original B, then fewer changed terms, then old graph.
    ranked.sort(key=lambda r: (r['metrics']['edits'], r['setting']['name'] != 'B_frozen',
                              sum([r['setting']['temperature'] != 1., r['setting']['geometry'] > 0, r['setting']['validity'] > 0]),
                              r['setting']['graph'] != 'old', r['setting']['name']))
    winner = ranked[0]
    # A one-edit win on 830 characters is too fragile to promote in this last trial.
    eligible = (winner['paired_vs_B']['saved_edits'] >= 2 and winner['paired_vs_B']['improved_writers'] >= 2
                and winner['paired_vs_B']['Han_SD_change'] <= 0)
    selected = winner['setting'] if eligible else settings[0]
    return {'selected': selected, 'raw_tuning_winner': winner['setting'], 'promotion_gate_passed': eligible,
            'rule': 'tuning minimum edits, ties B/simpler/old graph; require >=2 saved edits on >=2 writers and no Han S+D increase',
            'diagnostic_used_for_selection': False, 'baseline_edits': baseline_edits, 'ranked': ranked}


def initialize(folder, device='cpu'):
    global DEVICE,new_model,expanded_classes,VALIDITY_STATE,GEOMETRY_MODEL,COLLECT_FEATURES,new_lm,FIXED_DECODE,recognize_crops
    folder=Path(folder);config=json.loads((folder/'inference_config.json').read_text(encoding='utf-8'))
    receipt=json.loads((folder/'sha256.json').read_text(encoding='utf-8'))
    for name,expected in receipt.items():assert digest_file(folder/name)==expected,'Handoff file changed: '+name
    DEVICE=torch.device(device);torch.set_num_threads(4)
    cp=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    expanded_classes=cp['classes'];new_model=CharacterCNN(len(expanded_classes)).to(DEVICE).eval()
    new_model.load_state_dict(cp['model']);COLLECT_FEATURES=False
    fitted=json.loads((folder/'scoring_models.json').read_text(encoding='utf-8'))
    VALIDITY_STATE=fitted['validity'];GEOMETRY_MODEL=fitted['geometry']
    FIXED_DECODE=config['fixed_decode'];recognize_crops=score_crops_j
    texts=json.loads((folder/'lm_training_texts.json').read_text(encoding='utf-8'))
    new_lm=CharacterNGramLM(texts,expanded_classes,LM_CONFIG)
    return config

def recognize_line(image,setting):
    if not isinstance(image,Image.Image):image=Image.open(image).convert('L')
    return predict_setting_j(build_bundle_j(image,setting['graph']),setting)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Frozen segmentation + CNN line recognizer')
    parser.add_argument('image');parser.add_argument('--device',default='cpu')
    args=parser.parse_args();config=initialize(Path(__file__).resolve().parent,args.device)
    print(json.dumps(recognize_line(args.image,config['setting']),ensure_ascii=False))
