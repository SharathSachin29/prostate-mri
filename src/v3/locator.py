"""L0/L1/L2 locator architecture and L3 image-only continuity wrapper."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from skimage.transform import resize
from src.models.box_locator import CoarseProstateUNet
from src.preprocessing.nifti_utils import normalize_mri_slice
from src.v3.geometry import adjacent_indices,recover_boxes

VARIANTS={"L0":(128,1),"L1":(192,1),"L2":(192,3)}
def make_locator(variant):
    size,channels=VARIANTS[variant]
    model=CoarseProstateUNet(base_ch=16)
    if channels==3:model.enc1[0]=nn.Conv2d(3,16,3,padding=1,bias=False)
    return model

def locator_input(vol,z,variant):
    size,c=VARIANTS[variant]
    ids=(z,) if c==1 else adjacent_indices(z,vol.shape[2])
    return np.stack([resize(normalize_mri_slice(vol[:,:,i],as_uint8=False),(size,size),order=1,
                   preserve_range=True,anti_aliasing=True).astype(np.float32) for i in ids])

def augment(x,y,rng):
    # identical spatial augmentation for image and mask; independent appearance noise.
    if rng.random()<.5:x=x[:,:,::-1].copy();y=y[:,::-1].copy()
    h,w=y.shape; yy,xx=np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    bias=np.exp(rng.uniform(-.3,.3)*xx+rng.uniform(-.3,.3)*yy)
    x=np.clip(x,0,1)**rng.uniform(.75,1.35)
    x=(x-.5)*rng.uniform(.8,1.2)+.5
    x=x*bias+rng.normal(0,rng.uniform(0,.035),x.shape)
    return np.clip(x,0,1).astype(np.float32),y.copy()

def extract_box(prob,hw,threshold,min_area=20,pad=12):
    h,w=hw; ys,xs=np.where(prob>threshold)
    if ys.size<min_area:return None
    a,b=prob.shape
    out=(max(0,int(np.floor(xs.min()*w/b))-pad),max(0,int(np.floor(ys.min()*h/a))-pad),
         min(w,int(np.ceil((xs.max()+1)*w/b))+pad),min(h,int(np.ceil((ys.max()+1)*h/a))+pad))
    return out if out[2]>out[0] and out[3]>out[1] else None

@torch.no_grad()
def predict_locator(model,vol,variant,threshold,device,recover=False,batch=4):
    model.eval(); hw=vol.shape[:2]; n=vol.shape[2]; ps=[]
    for offset in range(0,n,batch):
        x=torch.from_numpy(np.stack([locator_input(vol,z,variant) for z in range(offset,min(n,offset+batch))])).to(device)
        with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
            p=model(x).sigmoid().float().cpu().numpy()[:,0]
        ps.extend(p)
    size=VARIANTS[variant][0]; min_area=max(20,round(20*(size/128)**2))
    boxes=[extract_box(p,hw,threshold,min_area) for p in ps]
    conf=[float(np.quantile(p,.98)) for p in ps]
    weak=[extract_box(p,hw,max(.15,threshold-.15),max(8,min_area//2)) for p in ps]
    status=["detected" if b is not None else "absent_or_unreliable" for b in boxes]
    if recover:
        boxes,status=recover_boxes(boxes,conf,weak,min_conf=max(.15,threshold-.15))
    # Standalone locator, at the same selected threshold; no GT processing.
    masks=np.stack([resize((p>threshold).astype(np.uint8),hw,order=0,preserve_range=True,anti_aliasing=False)>0 for p in ps],axis=2)
    return boxes,conf,status,masks
