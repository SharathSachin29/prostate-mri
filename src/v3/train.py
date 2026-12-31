"""Source-only experiments. Stage-level resume is validated by provenance."""
from pathlib import Path
import os, time
import numpy as np
import torch
from torch.nn import functional as F
from skimage.transform import resize
from src.v3.data import image_volume,label_volume,dice,metrics
from src.v3.locator import make_locator,locator_input,augment,predict_locator,VARIANTS
from src.v3.geometry import adjacent_indices,box_iou
from src.v3.integrity import sha256,seal,verify_artifact,sidecar,write_json,read_json
from src.models.box_locator import train_coarse_locator, predict_volume_boxes
from src.preprocessing.nifti_utils import compute_oracle_box_from_mask,normalize_mri_slice,perturb_bounding_box
from src.v3.tta import as_box,baseline_mask

def save_weights(path,state,identity):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(".tmp-"+path.name);torch.save(state,tmp);os.replace(tmp,path);seal(path,identity)

def load_weights(path,identity,device):
    verify_artifact(path,identity);return torch.load(path,map_location=device,weights_only=True)

def loss_fn(logit,y):
    p=logit.sigmoid();return F.binary_cross_entropy_with_logits(logit,y)+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)

def loc_predict(model,vol,spec,device):
    return predict_locator(model,vol,spec["variant"],spec["threshold"],device,spec["recover"])

def loc_stats(model,val,spec,device):
    t=time.perf_counter(); rows=[]
    for r in val:
        _,can,v=image_volume(r);g=label_volume(r,can)
        boxes,conf,status,m=loc_predict(model,v,spec,device)
        fg=0;hit=0;false=0;ious=[];cover=[];fp_area=[]
        for z,b in enumerate(boxes):
            a=g[:,:,z];gt=compute_oracle_box_from_mask(a)
            fg+=int(gt is not None);hit+=int(gt is not None and b is not None);false+=int(gt is None and b is not None)
            if gt is not None:
                ious.append(box_iou(gt,b));cover.append(float(a[b[1]:b[3],b[0]:b[2]].sum()/a.sum()) if b else 0.)
            elif b:fp_area.append((b[2]-b[0])*(b[3]-b[1])/a.size)
        rows.append({"patient_id":r["patient_id"],"fg":fg,"hit":hit,"false":false,
            "box_iou":float(np.mean(ious)) if ious else 0.,"coverage":float(np.mean(cover)) if cover else 0.,
            "fp_region_fraction":float(np.mean(fp_area)) if fp_area else 0.,**metrics(m,g,can.header.get_zooms()[:3])})
    recall=sum(r["hit"] for r in rows)/max(1,sum(r["fg"] for r in rows))
    precision=sum(r["hit"] for r in rows)/max(1,sum(r["hit"]+r["false"] for r in rows))
    return {**spec,"foreground_recall":recall,"foreground_precision":precision,"miss_rate":1-recall,
            "score":float(np.mean([r["coverage"] for r in rows]))*.7+precision*.3,
            "patient_dice":float(np.mean([r["dice"] for r in rows])),"seconds":time.perf_counter()-t,
            "peak_gpu_bytes":int(torch.cuda.max_memory_allocated(device)),"patients":rows}

def _preload_locator_vols(records,size):
    """Preload normalized resized single-channel volumes once for cross-site i.i.d. batching."""
    items=[]
    for r in records:
        _,can,v=image_volume(r);g=label_volume(r,can)
        xs=np.stack([resize(normalize_mri_slice(v[:,:,z],as_uint8=False),(size,size),order=1,
                            preserve_range=True,anti_aliasing=True).astype(np.float32) for z in range(v.shape[2])])
        ys=np.stack([resize(g[:,:,z].astype(np.float32),(size,size),order=0,
                            preserve_range=True,anti_aliasing=False).astype(np.float32) for z in range(v.shape[2])])
        items.append((r,can,v,g,xs,ys))
    return items

def _build_locator_sample(xs,ys,z,channels,variant,rng):
    ids=(z,) if channels==1 else adjacent_indices(z,xs.shape[0])
    x=np.stack([xs[i] for i in ids])
    y=ys[z]
    if variant!="L0":x,y=augment(x,y,rng)
    return x,y

def train_locators(root,train,val,device,identity,epochs,seed):
    from src.v3.locator import VARIANTS as _V
    reports=[];models={}
    for variant in VARIANTS:
        size,channels=_V[variant]
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        model=make_locator(variant).to(device);p=root/f"locator_{variant}.pth"
        # Batch 32 + global cross-site slice shuffle avoids single-patient BatchNorm collapse.
        ident={**identity,"kind":"locator","variant":variant,"epochs":epochs,"lr":.001,"batch":32,"weight_decay":1e-4,"global_shuffle":True}
        if p.exists():
            model.load_state_dict(load_weights(p,ident,device));models[variant]=model
        else:
            tr_items=_preload_locator_vols(train,size)
            va_items=_preload_locator_vols(val,size)
            # Global (volume_idx, z) index across ALL source hospitals
            tr_index=[(vi,z) for vi,it in enumerate(tr_items) for z in range(it[4].shape[0])]
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4);scaler=torch.amp.GradScaler("cuda")
            best=-1.;stale=0;best_state=None;batch_size=32
            for epoch in range(epochs):
                t_ep=time.perf_counter();model.train()
                perm=rng.permutation(len(tr_index))
                for start in range(0,len(perm),batch_size):
                    xs=[];ys=[]
                    for pi in perm[start:start+batch_size]:
                        vi,z=tr_index[int(pi)]
                        x,y=_build_locator_sample(tr_items[vi][4],tr_items[vi][5],z,channels,variant,rng)
                        xs.append(x);ys.append(y)
                    xb=torch.from_numpy(np.stack(xs)).to(device);yb=torch.from_numpy(np.stack(ys)[:,None]).float().to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda"):loss=loss_fn(model(xb),yb)
                    if not torch.isfinite(loss):raise RuntimeError("Nonfinite locator loss")
                    scaler.scale(loss).backward();scaler.step(opt);scaler.update()
                model.eval();ds=[]
                with torch.no_grad():
                    for _,_,_,_,vxs,vys in va_items:
                        n=vxs.shape[0]
                        preds=[]
                        for off in range(0,n,batch_size):
                            bx=np.stack([np.stack([vxs[i] for i in ((z,) if channels==1 else adjacent_indices(z,n))]) for z in range(off,min(n,off+batch_size))])
                            with torch.autocast(device_type="cuda"):
                                pr=(model(torch.from_numpy(bx).to(device)).sigmoid()[:,0]>.5).cpu().numpy()
                            preds.append(pr)
                        vp=np.concatenate(preds,axis=0)
                        ds.append(dice(vp,vys>0))
                m=float(np.mean(ds));print(f"locator {variant} {epoch+1} {m:.6f} ({time.perf_counter()-t_ep:.1f}s)",flush=True)
                if m>best:best=m;stale=0;best_state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
                else:stale+=1
                if stale>=6:break
            save_weights(p,best_state,ident);model.load_state_dict(best_state);models[variant]=model
        for th in (.25,.35,.45,.5):
            for rec in ((False,) if variant=="L0" else (False,True)):
                reports.append(loc_stats(model,val,{"variant":variant,"threshold":th,"recover":rec},device))
    # Prespecified localization ranking. L0 architecture plus new controlled training, not a historical checkpoint.
    l0=next(x for x in reports if x["variant"]=="L0" and x["threshold"]==.35 and not x["recover"])
    best=max(reports,key=lambda x:x["score"])
    spec=lambda x:{k:x[k] for k in ("variant","threshold","recover")}
    output={"L0":spec(l0),"selected":spec(best),"reports":reports}
    write_json(root/"locator_selection.json",output);return models,output

def prompt(mode,gt,pred,hw,rng):
    h,w=hw;oracle=compute_oracle_box_from_mask(gt,padding_px=4)
    # A source-only synthetic background prompt trains the model to reject false-positive boxes.
    if oracle is None:oracle=(w//4,h//4,3*w//4,3*h//4)
    if mode=="mix":mode="predicted" if rng.random()<.5 else "noisy"
    if mode=="predicted" and pred is not None:return pred
    if mode=="predicted":mode="noisy"
    strength=.08 if mode=="oracle_perturbed" else .35
    return perturb_bounding_box(oracle,hw,strength,strength,rng)

def _preload_adapter_vols(records,loc,spec,device):
    """Preload canonical volumes, masks, image hashes, and frozen locator boxes once."""
    items=[]
    for r in records:
        _,can,v=image_volume(r);g=label_volume(r,can);ih=sha256(r["image_path"])
        boxes=loc_predict(loc,v,spec,device)[0]
        items.append({"r":r,"v":v,"g":g,"hw":v.shape[:2],"ih":ih,"boxes":boxes})
    return items

def train_adapters(root,model,cache,train,val,device,identity,epochs,seed,locators,selection):
    spec=selection["selected"];loc=locators[spec["variant"]];reports={}
    torch.manual_seed(seed);initial={k:v.detach().cpu().clone() for k,v in model.adapter.state_dict().items()}
    tr_items=_preload_adapter_vols(train,loc,spec,device)
    va_items=_preload_adapter_vols(val,loc,spec,device)
    tr_index=[(vi,z) for vi,it in enumerate(tr_items) for z in range(it["v"].shape[2])]
    for mode in ("oracle_perturbed","noisy","predicted","mix"):
        path=root/f"adapter_{mode}.pth";ident={**identity,"kind":"adapter","mode":mode,"epochs":epochs,"locator":spec,"lr":.0001,"accum":4,"global_shuffle":True}
        model.adapter.load_state_dict(initial);rng=np.random.default_rng(seed)
        if path.exists():
            model.adapter.load_state_dict(load_weights(path,ident,device))
        else:
            opt=torch.optim.AdamW(model.adapter.parameters(),lr=.0001);scaler=torch.amp.GradScaler("cuda");best=-1.;stale=0;best_state=None
            for ep in range(epochs):
                t_ep=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);n=0
                perm=rng.permutation(len(tr_index))
                for pi in perm:
                    vi,z=tr_index[int(pi)];it=tr_items[vi]
                    b=prompt(mode,it["g"][:,:,z],it["boxes"][z],it["hw"],rng)
                    emb=cache.get(it["r"],it["v"],z,it["ih"]);y=torch.from_numpy(it["g"][:,:,z][None,None]).float().to(device)
                    with torch.autocast(device_type="cuda"):
                        loss=loss_fn(model.forward_from_embeddings(emb,as_box(b,it["hw"],device),it["hw"])["logits"],y)/4
                    if not torch.isfinite(loss):raise RuntimeError("Nonfinite adapter loss")
                    scaler.scale(loss).backward();n+=1
                    if n%4==0:scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                if n%4:scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                st=adapter_validation_preloaded(model,va_items,cache)
                print(f"adapter {mode} {ep+1} {st} ({time.perf_counter()-t_ep:.1f}s)",flush=True)
                if st["patient_dice"]>best:best=st["patient_dice"];stale=0;best_state=model.snapshot_adapter_state()
                else:stale+=1
                if stale>=5:break
            save_weights(path,best_state,ident);model.restore_adapter_state(best_state)
        reports[mode]=adapter_validation_preloaded(model,va_items,cache)
    output={"selected_mode":max(reports,key=lambda m:reports[m]["patient_dice"]),"reports":reports}
    write_json(root/"adapter_selection.json",output);return output

def adapter_validation_preloaded(model,va_items,cache):
    ds=[];fg=[]
    for it in va_items:
        g=it["g"];m=np.zeros_like(g)
        for z,b in enumerate(it["boxes"]):
            if b:m[:,:,z]=baseline_mask(model,cache.get(it["r"],it["v"],z,it["ih"]),b,it["hw"])
            if g[:,:,z].any():fg.append(dice(m[:,:,z],g[:,:,z]))
        ds.append(dice(m,g))
    return {"patient_dice":float(np.mean(ds)),"foreground_slice_dice":float(np.mean(fg)) if fg else None}

def adapter_validation(model,locator,spec,records,device,cache):
    return adapter_validation_preloaded(model,_preload_adapter_vols(records,locator,spec,device),cache)
