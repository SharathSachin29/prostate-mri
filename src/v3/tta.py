"""ROI-aware episodic adaptation. Always restore B1 in a finally block."""
from dataclasses import dataclass,asdict
import copy, math, time
import numpy as np
import torch
from src.adaptation.tta import generate_label_free_perturbed_boxes
from src.models.medsam_loader import scale_box_to_1024

@dataclass(frozen=True)
class V3TTAConfig:
    steps:int=1
    lr:float=1e-4
    lambda_e:float=1.
    lambda_c:float=1.
    lambda_r:float=.01
    roi:bool=True
    seed:int=42

def roi_weights(logits,box,enabled=True):
    w=torch.ones_like(logits)
    if not enabled:return w
    h,v=logits.shape[-2:]; x1,y1,x2,y2=box
    x1=max(0,min(v-1,int(x1*v/1024)));x2=max(x1+1,min(v,math.ceil(x2*v/1024)))
    y1=max(0,min(h-1,int(y1*h/1024)));y2=max(y1+1,min(h,math.ceil(y2*h/1024)))
    w.zero_();w[...,y1:y2,x1:x2]=1
    return w

def entropy(prob):
    p=prob.clamp(1e-6,1-1e-6)
    return -p*p.log()-(1-p)*(1-p).log()

def mean_region(t,w):return (t*w).sum()/w.sum().clamp_min(1.)

def snapshot(model,opt):
    return (model.snapshot_adapter_state(),copy.deepcopy(opt.state_dict()))

def restore(model,opt,state):
    model.restore_adapter_state(state[0]);opt.load_state_dict(copy.deepcopy(state[1]));opt.zero_grad(set_to_none=True);model.eval()

def as_box(box,hw,device):
    return torch.tensor(scale_box_to_1024(box,*hw),dtype=torch.float32,device=device).reshape(1,4)

@torch.no_grad()
def baseline_mask(model,emb,box,hw):
    model.eval()
    return (model.forward_from_embeddings(emb,as_box(box,hw,emb.device),output_size=hw)["logits"].sigmoid()[0,0]>.5).cpu().numpy()

def candidate(model,emb,box,hw,config,case_seed,confidence,previous_box_iou):
    if any(p.requires_grad for p in model.medsam.parameters()):raise ValueError("Foundation not frozen")
    pms=list(model.adapter.parameters());opt=torch.optim.AdamW(pms,lr=config.lr,weight_decay=0)
    state=snapshot(model,opt)
    anchors=[p.detach().clone() for p in pms]
    b=as_box(box,hw,emb.device)
    bx=b.flatten().tolist()
    pert=[torch.tensor(p,dtype=torch.float32,device=emb.device).reshape(1,4) for p in
          generate_label_free_perturbed_boxes(bx,num_perturbations=2,seed=case_seed)]
    def forward(t):return model.forward_from_embeddings(emb,t,output_size=hw)
    def features():
        o=forward(b);p=o["logits"].sigmoid();w=roi_weights(p,bx,config.roi)
        pert_probs=[forward(pb)["logits"].sigmoid() for pb in pert]
        disagreement=float(torch.stack([mean_region((q-p).square(),w) for q in pert_probs]).mean())
        return p,float(mean_region(entropy(p),w)),disagreement,float(o["iou_preds"].mean())
    model.eval()
    with torch.no_grad():pre,pre_ent,pre_dis,pre_quality=features()
    if not bool(torch.isfinite(pre).all()):raise RuntimeError("Nonfinite source prediction")
    base=(pre[0,0]>.5).cpu().numpy()
    start=time.perf_counter();grad=0.;finite=True
    try:
        model.train(True)
        for _ in range(config.steps):
            opt.zero_grad(set_to_none=True)
            p=forward(b)["logits"].sigmoid();w=roi_weights(p,bx,config.roi)
            e=mean_region(entropy(p),w)
            cons=torch.stack([mean_region((forward(pb)["logits"].sigmoid()-p).square(),w) for pb in pert]).mean()
            reg=sum((v-a).square().sum() for v,a in zip(pms,anchors))
            loss=config.lambda_e*e+config.lambda_c*cons+config.lambda_r*reg
            if not torch.isfinite(loss):finite=False;break
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(pms,1.)
            grad=float(norm)
            if not math.isfinite(grad):finite=False;break
            opt.step()
        model.eval()
        with torch.no_grad():
            post,post_ent,post_dis,post_quality=features()
            finite=finite and bool(torch.isfinite(post).all()) and all(bool(torch.isfinite(v).all()) for v in pms)
            drift=float(sum((v-a).square().sum() for v,a in zip(pms,anchors)).sqrt())
        final=(post[0,0]>.5).cpu().numpy() if finite else base.copy()
        overlap=(2*np.logical_and(base,final).sum())/max(1,int(base.sum()+final.sum()))
        fs={"quality_pre":pre_quality,"quality_delta":post_quality-pre_quality,"locator_conf":confidence,
            "box_neighbor_iou":previous_box_iou,"prompt_disagreement":post_dis,"prompt_delta":post_dis-pre_dis,
            "entropy":post_ent,"entropy_delta":post_ent-pre_ent,
            "area_change":abs(float(final.mean()-base.mean())),"disagreement":1-float(overlap) if base.any() or final.any() else 0.,
            "drift":drift,"gradient_norm":grad}
        finite=finite and all(math.isfinite(v) for v in fs.values())
        # Preserve JSON compatibility and force rejection for any numerical issue.
        fs={k:float(v) if math.isfinite(v) else 0. for k,v in fs.items()}
        catastrophic=not finite or (bool(base.any()) and not bool(final.any())) or float(final.mean())>.85
        return {"base":base,"candidate":final,"features":fs,"catastrophic":catastrophic,
                "adapt_sec":time.perf_counter()-start}
    finally:
        restore(model,opt,state)
        restored=model.snapshot_adapter_state()
        if any(not torch.equal(restored[k],v) for k,v in state[0].items()) or opt.state_dict()!=state[1]:
            raise RuntimeError("Episodic state restoration failed")
        if not np.array_equal(base,baseline_mask(model,emb,box,hw)):
            raise RuntimeError("Pre-adaptation mask not restored")
