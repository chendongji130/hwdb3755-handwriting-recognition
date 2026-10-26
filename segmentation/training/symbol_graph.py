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
