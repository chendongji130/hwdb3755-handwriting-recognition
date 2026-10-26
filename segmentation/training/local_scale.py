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
