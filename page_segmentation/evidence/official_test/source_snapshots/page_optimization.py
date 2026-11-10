"""Independent B1 experiments; frozen B0 and recognizer files remain untouched."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from page_segmentation import grayscale,segment_page


@dataclass
class OptimizedLine:
    order: int
    working_bbox: list[int]
    bbox: list[int]
    polygon: list[list[float]]
    crop_to_page: list[list[float]]
    image: Image.Image
    mask: np.ndarray | None = None


def transform_points(points,matrix):
    points=np.asarray(points,dtype=float).reshape(-1,2)
    homogeneous=np.c_[points,np.ones(len(points))]@np.asarray(matrix,dtype=float).T
    return homogeneous[:,:2]/homogeneous[:,2:3]


def rotation_matrix(shape,angle):
    """Expanded canvas and pixel-centre transform: no clipped corner strokes."""
    height,width=shape
    affine=cv2.getRotationMatrix2D(((width-1)/2,(height-1)/2),float(angle),1.)
    homogeneous=np.vstack([affine,[0.,0.,1.]])
    corners=transform_points([[-.5,-.5],[width-.5,-.5],[width-.5,height-.5],[-.5,height-.5]],homogeneous)
    low=corners.min(axis=0);high=corners.max(axis=0)
    homogeneous[:2,2]-=low+.5
    return homogeneous,(int(math.ceil(high[0]-low[0])),int(math.ceil(high[1]-low[1])))


def estimate_angle(image,config):
    _,binary=cv2.threshold(image,0,1,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    if binary.sum()<12:return 0.,{'reason':'insufficient_foreground'}
    scale=min(1.,config['analysis_width']/image.shape[1])
    small=cv2.resize(binary,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST) if scale<1 else binary
    def score(angle):
        if abs(angle)<1e-8:rotated=small
        else:
            matrix,size=rotation_matrix(small.shape,angle)
            rotated=cv2.warpAffine(small,matrix[:2],size,flags=cv2.INTER_NEAREST,borderValue=0)
        projection=rotated.sum(axis=1,dtype=np.float64)
        return float(np.sum(projection**2)/max(1.,projection.sum())**2)
    limit=config['max_angle'];step=config['coarse_step']
    coarse=np.arange(-limit,limit+step/2,step)
    records=[(float(angle),score(float(angle))) for angle in coarse]
    winner=max(records,key=lambda x:(x[1],-abs(x[0])))
    fine=np.arange(max(-limit,winner[0]-step),min(limit,winner[0]+step)+config['fine_step']/2,config['fine_step'])
    records.extend((float(angle),score(float(angle))) for angle in fine)
    angle,best=max(records,key=lambda x:(x[1],-abs(x[0])))
    baseline=score(0.);gain=best/max(baseline,1e-12)-1
    applied=angle if gain>=config['minimum_gain'] and abs(angle)>=config['minimum_angle'] else 0.
    return float(applied),{'estimated_correction_degrees':float(angle),'applied_correction_degrees':float(applied),
                           'projection_score_gain':float(gain),'at_search_boundary':abs(angle)>=limit-config['fine_step'],
                           'note':'Projection concentration is a heuristic, not calibrated confidence.'}


def deskew(image,config):
    angle,diagnostics=estimate_angle(image,config)
    if not angle:return image.copy(),np.eye(3),diagnostics
    matrix,size=rotation_matrix(image.shape,angle)
    working=cv2.warpAffine(image,matrix[:2],size,flags=cv2.INTER_CUBIC,borderValue=255)
    # Public boxes use image edges, whereas OpenCV's affine uses pixel centres.
    plus=np.array([[1,0,.5],[0,1,.5],[0,0,1.]])
    minus=np.array([[1,0,-.5],[0,1,-.5],[0,0,1.]])
    work_to_page=plus@np.linalg.inv(matrix)@minus
    return working,work_to_page,diagnostics


def make_lines(working,boxes,work_to_page,original_shape,masks=None):
    height,width=original_shape;lines=[]
    for i,box in enumerate(boxes):
        x0,y0,x1,y1=map(int,box)
        polygon=transform_points([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],work_to_page)
        low=polygon.min(axis=0);high=polygon.max(axis=0)
        original_box=[max(0,math.floor(low[0])),max(0,math.floor(low[1])),
                      min(width,math.ceil(high[0])),min(height,math.ceil(high[1]))]
        matrix=np.asarray(work_to_page)@np.array([[1,0,x0],[0,1,y0],[0,0,1.]])
        crop=working[y0:y1,x0:x1].copy()
        mask=None if masks is None else masks[i]
        if mask is not None:crop[~mask]=255
        lines.append(OptimizedLine(i,list(map(int,box)),original_box,polygon.tolist(),matrix.tolist(),Image.fromarray(crop),mask))
    return lines


def split_tall_bands(working,boxes,b0_diagnostics,config):
    if len(boxes)<3:return boxes,[]
    heights=[b[3]-b[1] for b in boxes];typical=float(np.median(heights))
    peaks=b0_diagnostics.get('peaks_y',[])
    pitch=float(np.median(np.diff(peaks))) if len(peaks)>1 else typical
    scale=b0_diagnostics['character_scale_px'];sigma=b0_diagnostics['sigma_px']
    threshold=b0_diagnostics['threshold_otsu'];pad=max(2,round(scale*.08))
    output=[];checks=[]
    for box in boxes:
        x0,y0,x1,y1=box
        if y1-y0<typical*config['suspicious_height_ratio']:
            output.append(box);continue
        foreground=working[y0:y1]<threshold
        projection=gaussian_filter1d(foreground.sum(axis=1).astype(float),sigma,mode='constant')
        distance=max(1,round(max(scale*config['minimum_distance_scale_ratio'],pitch*config['minimum_distance_pitch_ratio'])))
        local,_=find_peaks(projection,distance=distance,prominence=projection.max()*config['local_prominence_ratio'])
        if len(local)<2:
            output.append(box);checks.append({'box':box,'split':False,'reason':'no_second_supported_peak'});continue
        seams=[int(a+1+np.argmin(projection[a+1:b])) for a,b in zip(local,local[1:])]
        boundaries=[0,*seams,y1-y0];new=[]
        for low,high in zip(boundaries,boundaries[1:]):
            ys,xs=np.nonzero(foreground[low:high])
            if not len(xs):continue
            new.append([max(0,int(xs.min())-pad),max(y0+low,y0+low+int(ys.min())-pad),
                        min(working.shape[1],int(xs.max())+1+pad),min(y0+high,y0+low+int(ys.max())+1+pad)])
        if len(new)<2:output.append(box)
        else:output.extend(new)
        checks.append({'box':box,'split':len(new)>=2,'local_peaks':local.tolist(),'new_boxes':new})
    return output,checks


def curved_regions(working,boxes,b0_diagnostics,config):
    height,width=working.shape
    if len(boxes)<2:return np.zeros((height,width),dtype=np.int32),[]
    _,foreground=cv2.threshold(working,0,1,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    scale=b0_diagnostics['character_scale_px']
    # Smoothed local ink density makes a path crossing strokes expensive.
    cost=cv2.GaussianBlur(foreground.astype(np.float32),(0,0),sigmaX=max(1,scale*.08),sigmaY=max(.7,scale*.025))
    step=max(4,round(scale*config['horizontal_step_scale_ratio']))
    xvalues=np.unique(np.r_[np.arange(0,width,step),width-1]).astype(int)
    maximum_change=max(1,round(step*config['maximum_slope']))
    centres=[(box[1]+box[3])/2 for box in boxes];paths=[]
    for upper,lower,c1,c2 in zip(boxes,boxes[1:],centres,centres[1:]):
        seed=(upper[3]+lower[1])/2
        half=max(scale*.2,(c2-c1)*config['search_half_pitch_ratio'])
        low=max(1,math.ceil(c1+scale*.12),math.floor(seed-half))
        high=min(height-2,math.floor(c2-scale*.12),math.ceil(seed+half))
        if high<=low:
            paths.append(np.full(width,round(seed),dtype=np.int32));continue
        ys=np.arange(low,high+1)
        local=cost[ys[:,None],xvalues[None,:]]
        local=local+config['anchor_weight']*np.abs(ys[:,None]-seed)/max(1,scale)
        previous=local[:,0].copy();back=np.zeros((len(xvalues),len(ys)),dtype=np.int16)
        for column in range(1,len(xvalues)):
            candidates=[]
            for dy in range(-maximum_change,maximum_change+1):
                shifted=np.full(len(ys),np.inf)
                if dy>=0:shifted[dy:]=previous[:len(ys)-dy]
                else:shifted[:dy]=previous[-dy:]
                candidates.append(shifted+config['step_weight']*abs(dy))
            candidates=np.stack(candidates)
            choices=candidates.argmin(axis=0)
            previous=local[:,column]+candidates[choices,np.arange(len(ys))]
            back[column]=np.arange(len(ys))-(choices-maximum_change)
        path=np.empty(len(xvalues),dtype=np.int32);index=int(previous.argmin())
        for column in range(len(xvalues)-1,-1,-1):
            path[column]=ys[index]
            if column:index=int(back[column,index])
        paths.append(np.rint(np.interp(np.arange(width),xvalues,path)).astype(np.int32))
    # A boundary's permitted range lies between its adjacent line centres.
    for a,b in zip(paths,paths[1:]):
        if not np.all(a<b):raise ValueError('Curved line boundaries cross')
    owner=np.zeros((height,width),dtype=np.int32)
    rows=np.arange(height)[:,None]
    for path in paths:owner+=rows>=path[None,:]
    return owner,paths


def assign_components(working,owner,typical_height,config):
    _,labels,stats,_=cv2.connectedComponentsWithStats((working<255).astype(np.uint8),connectivity=8)
    result=owner.copy();moved=0;ambiguous=0
    for component in range(1,len(stats)):
        x,y,w,h,area=stats[component]
        mask=labels[y:y+h,x:x+w]==component
        values=owner[y:y+h,x:x+w][mask]
        counts=np.bincount(values,minlength=int(owner.max())+1)
        winner=int(counts.argmax());dominance=counts[winner]/max(1,area)
        if np.count_nonzero(counts)>1:
            if dominance>=config['minimum_dominance'] and h<=typical_height*config['maximum_component_height_ratio']:
                roi=result[y:y+h,x:x+w];moved+=int(np.count_nonzero(roi[mask]!=winner));roi[mask]=winner
            else:ambiguous+=1
    return result,{'reassigned_foreground_pixels':moved,'unresolved_cross_region_components':ambiguous}


def owner_crops(working,owner,count,scale):
    foreground=working<255;pad=max(2,round(scale*.08));boxes=[];masks=[]
    for i in range(count):
        ys,xs=np.nonzero(foreground&(owner==i))
        if not len(xs):continue
        x0=max(0,int(xs.min())-pad);x1=min(working.shape[1],int(xs.max())+1+pad)
        y0=max(0,int(ys.min())-pad);y1=min(working.shape[0],int(ys.max())+1+pad)
        boxes.append([x0,y0,x1,y1]);masks.append(owner[y0:y1,x0:x1]==i)
    return boxes,masks


def optimize_page(page_image,variant,config):
    image=grayscale(page_image)
    if variant=='baseline':working=image.copy();inverse=np.eye(3);diagnostics={'applied_correction_degrees':0.}
    elif variant in ['deskew','deskew_split','curved','assigned']:working,inverse,diagnostics=deskew(image,config['deskew'])
    elif variant=='split':working=image.copy();inverse=np.eye(3);diagnostics={'applied_correction_degrees':0.}
    else:raise ValueError(f'Unknown optimization variant: {variant}')
    baseline=segment_page(working)
    boxes=[line.bbox for line in baseline.lines]
    if variant in ['split','deskew_split','curved','assigned']:
        boxes,checks=split_tall_bands(working,boxes,baseline.diagnostics,config['split'])
        diagnostics['split_checks']=checks
    masks=None
    if variant in ['curved','assigned'] and boxes:
        owner,paths=curved_regions(working,boxes,baseline.diagnostics,config['paths'])
        diagnostics['curved_paths']=[{'min_y':int(p.min()),'max_y':int(p.max())} for p in paths]
        if variant=='assigned':
            owner,changes=assign_components(working,owner,float(np.median([b[3]-b[1] for b in boxes])),config['assignment'])
            diagnostics['assignment']=changes
        boxes,masks=owner_crops(working,owner,len(boxes),baseline.diagnostics['character_scale_px'])
    lines=make_lines(working,boxes,inverse,image.shape,masks)
    return {'status':baseline.status,'lines':lines,'working':working,'work_to_page':inverse,
            'diagnostics':{**diagnostics,'b0':baseline.diagnostics}}
