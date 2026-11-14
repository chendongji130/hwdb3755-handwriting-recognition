"""Image-only line segmentation for upright, single-column handwritten pages.

No annotation, transcript, line count or writer information is accepted.
Coordinates returned are in the optionally deskewed image coordinate system.
"""
import cv2,numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

def rotate(image,angle):
    h,w=image.shape
    m=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
    # Expanded canvas retains edge writing.
    c,s=abs(m[0,0]),abs(m[0,1]);nw=int(np.ceil(h*s+w*c));nh=int(np.ceil(h*c+w*s))
    m[0,2]+=(nw-w)/2;m[1,2]+=(nh-h)/2
    return cv2.warpAffine(image,m,(nw,nh),flags=cv2.INTER_LINEAR,borderValue=255),m

def estimate_skew(image):
    scale=min(1.,900/image.shape[1]);small=cv2.resize(image,None,fx=scale,fy=scale)
    binary=cv2.threshold(small,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    if not np.any(binary):return 0.
    scores=[]
    for angle in np.arange(-6,6.001,.5):
        r,_=rotate(255-binary,float(angle));p=(r<128).sum(1).astype(float)
        scores.append((float(np.dot(p,p)),float(angle)))
    return max(scores,key=lambda x:x[0])[1]

def seam(binary,center,low,high):
    """Minimum-ink boundary in a limited corridor, using pixels only."""
    low=max(0,int(low));high=min(binary.shape[0],int(high)+1)
    if high-low<2:return np.full(binary.shape[1],int(center),np.int32)
    region=binary[low:high].astype(np.float32)
    cost=cv2.GaussianBlur(region,(0,0),sigmaX=1.5,sigmaY=1.5)*20
    cost+=((np.arange(high-low)[:,None]+low-center)/max(1,high-low))**2*.08
    h,w=cost.shape;trace=np.zeros((h,w),np.int8);previous=cost[:,0].copy()
    for x in range(1,w):
        candidates=np.stack([np.r_[np.inf,previous[:-1]]+.06,previous,np.r_[previous[1:],np.inf]+.06])
        choice=candidates.argmin(0);trace[:,x]=choice.astype(np.int8)-1
        previous=cost[:,x]+candidates[choice,np.arange(h)]
    path=np.zeros(w,np.int32);path[-1]=int(previous.argmin())
    for x in range(w-1,0,-1):path[x-1]=path[x]+trace[path[x],x]
    return path+low

def detect_lines(image,config):
    if image.ndim!=2:raise ValueError('Expected a grayscale page')
    cv2.setNumThreads(4)
    angle=estimate_skew(image) if config.get('deskew',False) else 0.
    if angle:working,m=rotate(image,angle)
    else:working=image.copy();m=np.array([[1.,0.,0.],[0.,1.,0.]])
    inv=cv2.threshold(working,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    ys,xs=np.where(inv>0)
    if not len(xs):return {'image':working,'angle':angle,'matrix':m.tolist(),'lines':[]}
    x0,x1=max(0,int(xs.min())-4),min(working.shape[1],int(xs.max())+5)
    y0,y1=max(0,int(ys.min())-4),min(working.shape[0],int(ys.max())+5)
    roi=inv[y0:y1,x0:x1]
    scale=min(1.,1000/roi.shape[1]);small=cv2.resize(roi,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    binary=(small>80).astype(np.uint8)
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(binary,8)
    heights=[h for x,y,w,h,a in stats[1:] if h>=8 and a>=20 and h<binary.shape[0]/3 and w<binary.shape[1]/4]
    char_height=float(np.percentile(heights,65)) if heights else 20.
    profile=gaussian_filter1d(binary.sum(1).astype(float),max(1.,char_height*config.get('smooth',.12)))
    peaks,props=find_peaks(np.pad(profile,(1,1)),distance=max(4,int(char_height*config.get('distance',.85))),
                           prominence=max(1.,float(profile.max())*config.get('prominence',.06)))
    peaks=peaks-1;peaks=peaks[(peaks>=0)&(peaks<len(profile))]
    if not len(peaks):peaks=np.array([int(profile.argmax())])
    boundaries=[np.zeros(binary.shape[1],np.int32)]
    for p,q in zip(peaks[:-1],peaks[1:]):
        lo=int(p+.2*(q-p));hi=int(q-.2*(q-p))
        center=lo+int(profile[lo:hi+1].argmin())
        if config.get('seams',False):boundary=seam(binary,center,p+.15*(q-p),q-.15*(q-p))
        else:boundary=np.full(binary.shape[1],center,np.int32)
        boundaries.append(boundary)
    boundaries.append(np.full(binary.shape[1],binary.shape[0],np.int32))
    # Upscale seams; pixels outside each band are white before tight cropping.
    full=[]
    for b in boundaries:
        full.append(np.clip(np.rint(np.interp(np.arange(roi.shape[1])*scale,np.arange(len(b)),b)/scale).astype(int),0,roi.shape[0]))
    lines=[];all_y=np.arange(roi.shape[0])[:,None];gray=working[y0:y1,x0:x1]
    for i,(upper,lower) in enumerate(zip(full[:-1],full[1:])):
        mask=(all_y>=upper[None,:])&(all_y<lower[None,:])
        fg=(roi>0)&mask;yy,xx=np.where(fg)
        if len(xx)<20:continue
        a,b,c,d=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
        crop=np.where(mask[b:d,a:c],gray[b:d,a:c],255).astype(np.uint8)
        # Ignore isolated tiny noise only, retaining short text lines and punctuation.
        if c-a<3 or d-b<3:continue
        polygon=[[x0+int(x),y0+int(upper[x])] for x in np.linspace(a,c-1,12,dtype=int)]
        polygon += [[x0+int(x),y0+int(lower[x])] for x in np.linspace(c-1,a,12,dtype=int)]
        lines.append({'box':[x0+a,y0+b,x0+c,y0+d],'polygon':polygon,'image':crop,'ink_pixels':int(len(xx))})
    return {'image':working,'angle':angle,'matrix':m.tolist(),'lines':lines,'character_height_estimate':char_height/scale,
            'projection_peaks':peaks.tolist(),'scale':scale}
