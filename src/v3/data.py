"""Image-only target I/O and source-labeled I/O; evaluation labels have a separate entrypoint."""
from pathlib import Path
import os
import numpy as np
import nibabel as nib
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from src.models.medsam_loader import preprocess_image_for_medsam
from src.preprocessing.nifti_utils import normalize_mri_slice
from src.v3.integrity import sha256,digest,seal,verify_artifact,sidecar

def image_volume(record):
    img=nib.load(record["image_path"]); can=nib.as_closest_canonical(img)
    vol=can.get_fdata(dtype=np.float32)
    if vol.ndim!=3 or not np.isfinite(vol).all():raise ValueError("Invalid 3D MRI")
    return img,can,vol

def label_volume(record,can):
    lab=nib.as_closest_canonical(nib.load(record["label_path"]))
    # Align with src/preprocessing/nifti_utils.py (affine_atol=1e-3): float32 NIfTI
    # rounding in BMC_Case02 (1.04e-4 mm) and BMC_Case07 (2.54e-4 mm) exceeds 1e-4.
    if lab.shape!=can.shape or not np.allclose(lab.affine,can.affine,rtol=0,atol=1e-3):
        raise ValueError(f"Image/label geometry mismatch: {record['patient_id']}")
    v=lab.get_fdata(dtype=np.float32)
    if not np.isfinite(v).all():raise ValueError("Nonfinite label")
    return v>0

def save_mask(path,mask,img,can):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tr=nib.orientations.ornt_transform(nib.io_orientation(can.affine),nib.io_orientation(img.affine))
    orig=nib.orientations.apply_orientation(mask.astype(np.uint8),tr)
    if orig.shape!=img.shape:raise ValueError("Unexpected inverse orientation")
    hdr=img.header.copy();hdr.set_data_dtype(np.uint8)
    n=nib.Nifti1Image(orig,img.affine,header=hdr)
    n.set_qform(img.affine,code=1);n.set_sform(img.affine,code=1)
    tmp=path.with_name(".tmp-"+path.name);nib.save(n,tmp);os.replace(tmp,path)

def dice(p,g):
    p=np.asarray(p,dtype=bool);g=np.asarray(g,dtype=bool)
    n=int(p.sum()+g.sum());return float(2*(p&g).sum()/n) if n else 1.

def metrics(p,g,spacing):
    p=np.asarray(p,dtype=bool);g=np.asarray(g,dtype=bool)
    tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum())
    hd=None
    if p.any() and g.any():
        a=p&~binary_erosion(p);b=g&~binary_erosion(g)
        d1=distance_transform_edt(~b,sampling=spacing)[a]
        d2=distance_transform_edt(~a,sampling=spacing)[b]
        hd=float(max(np.percentile(d1,95),np.percentile(d2,95)))
    return {"dice":dice(p,g),"iou":tp/(tp+fp+fn) if tp+fp+fn else 1.,
            "precision":tp/(tp+fp) if tp+fp else (1. if not g.any() else 0.),
            "recall":tp/(tp+fn) if tp+fn else (1. if not p.any() else 0.),
            "hd95":hd,"tp":tp,"fp":fp,"fn":fn}

class Embeddings:
    """Resume only after identity/hash verification; no cross-fold sharing."""
    def __init__(self,root,model,identity,device):
        self.root=Path(root);self.model=model;self.identity=identity;self.device=device
    def get(self,record,vol,z,image_hash):
        path=self.root/record["patient_id"]/f"{z:04d}.pt"
        identity={**self.identity,"image_sha256":image_hash,"patient_id":record["patient_id"],
                  "site":record["site"],"slice":z,"shape":list(vol.shape),
                  "dtype":"float16","preprocess":"p0.5-99.5 uint8; canonical; 1024 bicubic"}
        if path.exists() or sidecar(path).exists():
            verify_artifact(path,identity)
            x=torch.load(path,map_location="cpu",weights_only=True)
            if not isinstance(x,torch.Tensor) or tuple(x.shape)!=(1,256,64,64) or not torch.isfinite(x).all():raise ValueError("Invalid cached embedding")
        else:
            import shutil
            path.parent.mkdir(parents=True,exist_ok=True)
            if shutil.disk_usage(path.parent).free<2*1024**3:raise RuntimeError("Stop: less than 2 GiB free")
            image,_=preprocess_image_for_medsam(normalize_mri_slice(vol[:,:,z]))
            with torch.no_grad(),torch.autocast(device_type=self.device.type,enabled=self.device.type=="cuda"):
                x=self.model.encode_image(image.to(self.device)).detach().cpu().half()
            if not torch.isfinite(x).all():raise ValueError("Nonfinite embedding")
            tmp=path.with_name(".tmp-"+path.name);torch.save(x,tmp);os.replace(tmp,path);seal(path,identity)
        return x.float().to(self.device)
