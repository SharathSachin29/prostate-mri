"""Versioned LOSO stages. All expensive commands are explicit; target inference has no label input."""
from pathlib import Path
import os, shutil, subprocess, sys, time, csv
from dataclasses import asdict
from configs.paths import get_paths
from src.v3.integrity import *
from src.v3.geometry import box_iou
from src.v3.risk import decide,score,matched_random

PREPROCESS={"canonical":True,"percentiles":[.5,99.5],"medsam_size":1024,"uint8":True,"embedding_dtype":"float16"}
MODES=("L0_REFERENCE","LOC","LOC_ONLY_IMPROVEMENT","B9","B10","B11","B12","B13","B14","B15")
RANDOM_SEEDS=(42,43,44,45,46)
FROZEN_SITES=("BMC","I2CVB","RUNMC","UCL")

def root_for(runid,site,kind="v3"):
    return get_paths().project_root/"runs"/kind/safe_id(runid)/safe_id(site)

def read_splits(site):
    p=get_paths();d=p.splits_dir/"prostate"/f"lovo_{site}"
    def records(name):
        rows=read_rows(d/f"{name}_volumes.csv");out=[]
        for r in rows:
            s=r["vendor"];safe_id(s)
            # Resolve only explicitly corrected data (never silently fall back to raw).
            def corrected(k):
                x=Path(r[k]);candidate=p.prostate_corrected_dir/s/x.name
                if not candidate.is_file() and k=="image_path":raise FileNotFoundError(f"Corrected image absent: {candidate}")
                return str(candidate.resolve())
            out.append({"patient_id":r["patient_id"],"site":s,"image_path":corrected("image_path"),"label_path":corrected("label_path")})
        return out
    tr,va,te=[records(n) for n in ("source_train","source_val","target_test")]
    verify_splits(tr,va,te,site);return tr,va,te

def code_identity():
    p=get_paths().project_root
    files=[p/"configs/paths.py",p/"scripts/v3_pipeline.py"]+list((p/"src/v3").glob("*.py"))+list((p/"src/models").glob("*.py"))+list((p/"src/preprocessing").glob("*.py"))+list((p/"src/adaptation").glob("*.py"))
    return digest({str(x.relative_to(p)):sha256(x) for x in sorted(files)})

def prepare(root,site,seed,epochs):
    p=get_paths();tr,va,te=read_splits(site);root.mkdir(parents=True,exist_ok=True)
    target=target_image_records(te);validate_target(target,site)
    ident=artifact_record("fold",site,tr,va,p.medsam_checkpoint,PREPROCESS,{"epochs":epochs,"code_sha256":code_identity()},seed)
    target_hash=digest(records_identity(target,labeled=False))
    for name,val in (("source_train",tr),("source_val",va),("target_images",target),("evaluation_labels",te),("identity",ident),("target_identity",{"manifest":digest(target),"content":target_hash})):
        write_once(root/f"{name}.json",val)
    print("Prepared",site,len(tr),len(va),len(te),flush=True)

def foundation(seed=42):
    import torch
    from src.models.medsam_loader import load_medsam_model
    from src.models.adapters import SafeMedSAMModel
    if not torch.cuda.is_available():raise RuntimeError("CUDA required for local experiments")
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    m=SafeMedSAMModel(load_medsam_model(freeze_all=True),bottleneck_dim=64)
    if sum(p.numel() for p in m.adapter.parameters())!=70208:raise ValueError("Unexpected adapter architecture")
    return m,next(m.parameters()).device

def identity(root):
    x=read_json(root/"identity.json")
    if x["foundation_sha256"]!=sha256(get_paths().medsam_checkpoint) or x["configuration"]["code_sha256"]!=code_identity() or x["software"]!=software_versions():
        raise ValueError("Run identity mismatch; use a new run ID")
    return x

def source(root,site):
    x=identity(root);tr=read_json(root/"source_train.json");va=read_json(root/"source_val.json")
    if any(r["site"]==site for r in tr+va) or digest(tr)!=x["train_manifest_sha256"] or digest(va)!=x["val_manifest_sha256"] or digest(records_identity(tr)+records_identity(va))!=x["source_content_sha256"]:raise ValueError("Source identity changed")
    return x,tr,va

def source_stage(root,site):
    from src.v3.train import train_locators,train_adapters
    from src.v3.data import Embeddings
    x,tr,va=source(root,site)
    if (root/"training_complete.json").exists():
        verify_artifact(root/"training_complete.json",x);verify_files(root,read_json(root/"training_complete.json"));return
    model,device=foundation(x["seed"])
    cache=Embeddings(root/"embeddings"/"source",model,x,device)
    locs,sel=train_locators(root,tr,va,device,x,x["configuration"]["epochs"],x["seed"])
    train_adapters(root,model,cache,tr,va,device,x,x["configuration"]["epochs"],x["seed"],locs,sel)
    record_files(root,root/"training_complete.json",x,[p for p in root.glob("*.pth")]+list(root.glob("*.pth.provenance.json"))+[root/"locator_selection.json",root/"adapter_selection.json"])

def record_files(root,marker,ident,paths):
    obj={str(p.relative_to(root)):sha256(p) for p in paths}
    write_once(marker,obj);seal(marker,ident)

def verify_files(root,files):
    for p,h in files.items():
        if sha256(root/p)!=h:raise ValueError(f"Changed sealed file: {p}")

def trained(root,x,model,device,mode=None):
    from src.v3.locator import make_locator
    verify_artifact(root/"training_complete.json",x);verify_files(root,read_json(root/"training_complete.json"))
    ls=read_json(root/"locator_selection.json");ads=read_json(root/"adapter_selection.json")
    import torch
    def load(p):
        side=read_json(sidecar(p));ident=side["identity"]
        if any(ident.get(k)!=v for k,v in x.items() if k!="kind"):raise ValueError("Wrong fold checkpoint")
        return torch.load(verify_artifact(p,ident),map_location=device,weights_only=True)
    locs={}
    for spec in (ls["L0"],ls["selected"]):
        v=spec["variant"]
        if v not in locs:
            l=make_locator(v).to(device);l.load_state_dict(load(root/f"locator_{v}.pth"));l.eval();locs[v]=l
    model.restore_adapter_state(load(root/f"adapter_{mode or ads['selected_mode']}.pth"))
    return locs,ls,ads,load(root/"adapter_oracle_perturbed.pth")

def grid():
    from src.v3.tta import V3TTAConfig
    return [V3TTAConfig(steps=s,lr=lr,lambda_c=c,lambda_r=.01 if c else .001)
            for s in (1,3) for lr in (5e-5,1e-4,5e-4) for c in (0.,1.)]

def box_neighbors(boxes,z):
    vals=[box_iou(boxes[z],boxes[i]) for i in (z-1,z+1) if 0<=i<len(boxes) and boxes[i] is not None]
    return max(vals,default=0.)

def calibrate(root,site):
    import numpy as np
    from src.v3.data import Embeddings,image_volume,label_volume,dice
    from src.v3.train import loc_predict
    from src.v3.tta import candidate
    from src.v3.risk import fit_risk
    x,tr,va=source(root,site);out=root/"calibration.json"
    if out.exists():verify_artifact(out,x);return
    m,dev=foundation(x["seed"]);locs,ls,ads,_=trained(root,x,m,dev);spec=ls["selected"];loc=locs[spec["variant"]]
    cache=Embeddings(root/"embeddings"/"source",m,x,dev)
    cfgs=grid();data=[[] for _ in cfgs]
    for r in va:
        _,can,v=image_volume(r);g=label_volume(r,can);ih=sha256(r["image_path"])
        boxes,conf,_,_=loc_predict(loc,v,spec,dev)
        for z,b in enumerate(boxes):
            if not b:continue
            e=cache.get(r,v,z,ih)
            for k,c in enumerate(cfgs):
                res=candidate(m,e,b,v.shape[:2],c,x["seed"]+z,conf[z],box_neighbors(boxes,z))
                gain=dice(res["candidate"],g[:,:,z])-dice(res["base"],g[:,:,z])
                data[k].append({"patient_id":r["patient_id"],"site":r["site"],"z":z,"gain":gain,"features":res["features"],"catastrophic":res["catastrophic"]})
        print("calibration",r["patient_id"],flush=True)
    if not data[0]:raise RuntimeError("No source candidates; calibration blocked")
    def mean_gain(records):
        p={}
        for r in records:p.setdefault(r["patient_id"],[]).append(0. if r["catastrophic"] else r["gain"])
        return float(np.mean([np.mean(v) for v in p.values()]))
    index=max(range(len(cfgs)),key=lambda k:mean_gain(data[k]))
    rows=data[index];risk=fit_risk(rows,site)
    q=[float(np.quantile([r["features"]["locator_conf"] for r in rows],.05)),float(np.quantile([r["features"]["locator_conf"] for r in rows],.95))]
    # Entropy threshold chosen by patient-macro source gain over fixed quantiles.
    entropy=[]
    for quant in (.25,.5,.75,1.):
        th=float(np.quantile([r["features"]["entropy_delta"] for r in rows],quant))
        vals=[{**r,"gain":r["gain"] if r["features"]["entropy_delta"]<=th else 0.} for r in rows]
        entropy.append((mean_gain(vals),th))
    eth=max(entropy)[1]
    write_once(root/"source_candidate_rows.json",rows)
    write_once(out,{"config":asdict(cfgs[index]),"risk":risk,"confidence_range":q,"entropy_threshold":eth,
                    "grid":[{"config":asdict(c),"source_gain":mean_gain(d)} for c,d in zip(cfgs,data)],
                    "training_marker_sha256":sha256(root/"training_complete.json"),"source_rows_sha256":sha256(root/"source_candidate_rows.json")})
    seal(out,x)

def require_frozen(runid):
    for site in FROZEN_SITES:
        r=root_for(runid,site,"frozen")
        marker=r/"complete.json"
        if not marker.exists():raise ValueError(f"Frozen baseline incomplete for {site}")
        verify_artifact(marker,read_json(r/"identity.json"))  # Completion evidence only; never read baseline metrics in target inference.

def infer(root,site,baseline_runid,deployment_only=False):
    """Target masks cannot be opened by this stage: no evaluation-label manifest read."""
    import numpy as np
    import torch
    from src.v3.tta import candidate,baseline_mask,V3TTAConfig
    from src.v3.data import Embeddings,image_volume,save_mask
    from src.v3.train import loc_predict
    require_frozen(baseline_runid)
    x=identity(root);target=validate_target(read_json(root/"target_images.json"),site);ti=read_json(root/"target_identity.json")
    if ti!={"manifest":digest(target),"content":digest(records_identity(target,labeled=False))}:raise ValueError("Target image identity changed")
    cal=read_json(verify_artifact(root/"calibration.json",x))
    if cal["training_marker_sha256"]!=sha256(root/"training_complete.json"):raise ValueError("Calibration/adapter mismatch")
    ident={"fold":x,"target":ti,"calibration":sha256(root/"calibration.json"),"baseline_run":baseline_runid,"deployment_only":deployment_only}
    m,dev=foundation(x["seed"]);locs,ls,ads,oracle_state=trained(root,x,m,dev);spec=ls["selected"];l0=ls["L0"]
    state=m.snapshot_adapter_state();cache=Embeddings(root/"embeddings"/"target",m,x,dev)
    out=root/("deployment" if deployment_only else "predictions");out.mkdir(exist_ok=True)
    write_once(out/"identity.json",ident)
    cfg=V3TTAConfig(**cal["config"]);old=V3TTAConfig(steps=3,lr=.0005,lambda_r=0.,roi=False)
    for r in target:
        pid=r["patient_id"];pd=out/pid;pd.mkdir(exist_ok=True);done=pd/"complete.json"
        if done.exists():verify_artifact(done,ident);verify_files(pd,read_json(done));continue
        start=time.perf_counter();torch.cuda.reset_peak_memory_stats(dev)
        img,can,v=image_volume(r);ih=sha256(r["image_path"])
        boxes,conf,status,coarse=loc_predict(locs[spec["variant"]],v,spec,dev)
        l0boxes=loc_predict(locs[l0["variant"]],v,l0,dev)[0] if not deployment_only else boxes
        methods=("B15",) if deployment_only else MODES+tuple(f"B13_{s}" for s in RANDOM_SEEDS)
        masks={k:np.zeros(v.shape,dtype=bool) for k in methods};logs=[];eligible=[]
        if not deployment_only:masks["LOC"]=coarse
        for z,b in enumerate(boxes):
            info={"z":z,"box":list(b) if b else None,"L0_box":list(l0boxes[z]) if l0boxes[z] else None,"status":status[z],"confidence":conf[z],"action":"skip","reason":"no_box","risk":None}
            if not deployment_only and l0boxes[z]:
                m.restore_adapter_state(oracle_state)
                masks["L0_REFERENCE"][:,:,z]=baseline_mask(m,cache.get(r,v,z,ih),l0boxes[z],v.shape[:2])
                m.restore_adapter_state(state)
            if not b:logs.append(info);continue
            e=cache.get(r,v,z,ih);hw=v.shape[:2]
            base=baseline_mask(m,e,b,hw);masks["B15"][:,:,z]=base
            reliable=cal["risk"].get("enabled",False) and cal["confidence_range"][0]<=conf[z]<=cal["confidence_range"][1] and status[z]=="detected"
            if deployment_only and not reliable:
                info.update(reason="source_preflight_skip");logs.append(info);continue
            if not deployment_only:
                m.restore_adapter_state(oracle_state);masks["LOC_ONLY_IMPROVEMENT"][:,:,z]=baseline_mask(m,e,b,hw);m.restore_adapter_state(state)
                masks["B9"][:,:,z]=base
                orig=candidate(m,e,b,hw,old,x["seed"]+z,conf[z],box_neighbors(boxes,z))
                masks["B10"][:,:,z]=orig["candidate"]
            res=candidate(m,e,b,hw,cfg,x["seed"]+z,conf[z],box_neighbors(boxes,z))
            cand=res["candidate"];f=res["features"];action,reason=decide(f,res["catastrophic"],cal["risk"])
            if not deployment_only:
                masks["B11"][:,:,z]=cand
                masks["B12"][:,:,z]=cand if not res["catastrophic"] and f["entropy_delta"]<=cal["entropy_threshold"] else base
                masks["B14"][:,:,z]=cand if action=="accept" else base
                eligible.append(z)
            action15=action if reliable else "skip"
            if action15=="accept":masks["B15"][:,:,z]=cand
            info.update(action=action15,reason=reason if reliable else "source_preflight_skip",gate14=action,features=f,risk=score(f,cal["risk"]),
                        candidate_evaluated=True,catastrophic=res["catastrophic"],adapt_sec=res["adapt_sec"])
            logs.append(info)
        if not deployment_only:
            acts=[logs[z]["gate14"] for z in eligible]
            for seed in RANDOM_SEEDS:
                key=f"B13_{seed}";masks[key]=masks["B9"].copy()
                for z,a in zip(eligible,matched_random(acts,seed)):
                    if a=="accept":masks[key][:,:,z]=masks["B11"][:,:,z]
            masks["B13"]=masks[f"B13_{RANDOM_SEEDS[0]}"].copy()
        paths=[]
        for k,a in masks.items():
            p=pd/f"{k}.nii.gz";save_mask(p,a,img,can);paths.append(p)
        torch.cuda.synchronize(dev)
        log=pd/"decisions.json";write_json(log,{"patient_id":pid,"site":site,"slices":logs,"spacing":[float(t) for t in can.header.get_zooms()[:3]],
            "runtime_sec":time.perf_counter()-start,"peak_gpu_bytes":int(torch.cuda.max_memory_allocated(dev)),
            "parameters":m.parameter_summary(),"locator_parameters":sum(p.numel() for p in locs[spec["variant"]].parameters())})
        record_files(pd,done,ident,paths+[log])
        print("inference",site,pid,flush=True)
    record_files(out,out/"complete.json",ident,[out/r["patient_id"]/"complete.json" for r in target]+[sidecar(out/r["patient_id"]/"complete.json") for r in target])

def evaluate(root,site):
    import nibabel as nib
    import numpy as np
    from sklearn.metrics import roc_auc_score,average_precision_score
    from src.v3.data import image_volume,label_volume,metrics,dice
    out=root/"predictions";ident=read_json(out/"identity.json")
    verify_artifact(out/"complete.json",ident);verify_files(out,read_json(out/"complete.json"))
    target=validate_target(read_json(root/"target_images.json"),site);records=read_json(root/"evaluation_labels.json")
    if target_image_records(records)!=target:raise ValueError("Evaluation manifest mismatch")
    patient=[];sl=[]
    for r in records:
        pd=out/r["patient_id"];verify_artifact(pd/"complete.json",ident);verify_files(pd,read_json(pd/"complete.json"))
        _,can,v=image_volume(r);g=label_volume(r,can);spacing=can.header.get_zooms()[:3]
        preds={}
        for p in sorted(pd.glob("*.nii.gz")):
            n=nib.as_closest_canonical(nib.load(p))
            if n.shape!=can.shape or not np.allclose(n.affine,can.affine,atol=1e-4,rtol=0):raise ValueError("Prediction geometry mismatch")
            preds[p.name[:-7]]=n.get_fdata(dtype=np.float32)>0
        log=read_json(pd/"decisions.json");oracle=preds["B9"].copy();locs=[]
        for l in log["slices"]:
            z=l["z"];gt=g[:,:,z];b=l["box"];locs.append({"fg":bool(gt.any()),"detected":b is not None,"coverage":float(gt[b[1]:b[3],b[0]:b[2]].sum()/gt.sum()) if gt.any() and b else 0.})
            if l.get("candidate_evaluated"):
                gain=dice(preds["B11"][:,:,z],gt)-dice(preds["B9"][:,:,z],gt)
                if gain>0:oracle[:,:,z]=preds["B11"][:,:,z]
                sl.append({"patient_id":r["patient_id"],"gain":gain,"risk":l["risk"],"action":l["action"],"gate14":l["gate14"],"features":l["features"]})
        preds["ORACLE_RETROSPECTIVE"]=oracle
        patient.append({"patient_id":r["patient_id"],"methods":{m:metrics(a,g,spacing) for m,a in preds.items()},
                        "runtime_sec":log["runtime_sec"],"adaptation_sec":sum(l.get("adapt_sec",0) for l in log["slices"]),
                        "peak_gpu_bytes":log["peak_gpu_bytes"],"parameters":log["parameters"],"locator_parameters":log["locator_parameters"],"localization":locs})
    summary={};rng=np.random.default_rng(42)
    for m in patient[0]["methods"]:
        rs=[r["methods"][m] for r in patient];d=np.array([r["dice"] for r in rs]);gain=d-np.array([r["methods"]["B9"]["dice"] for r in patient])
        idx=rng.integers(0,len(d),size=(2000,len(d)));ci=np.quantile(gain[idx].mean(1),[.025,.975])
        hd=[r["hd95"] for r in rs if r["hd95"] is not None]
        tp=sum(r["tp"] for r in rs);fp=sum(r["fp"] for r in rs);fn=sum(r["fn"] for r in rs)
        summary[m]={"patient_macro":{k:float(np.mean([r[k] for r in rs])) for k in ("dice","iou","precision","recall")},
                    "micro_dice":2*tp/max(1,2*tp+fp+fn),"hd95_mm":float(np.mean(hd)) if hd else None,"undefined_hd95":len(rs)-len(hd),
                    "gain_vs_B9":float(gain.mean()),"paired_patient_bootstrap_ci":ci.tolist(),
                    "negative_transfer":{str(t):float(np.mean(gain<-t)) for t in (0,.005,.01,.02)}}
    riskrows=[r for r in sl if r["risk"] is not None];y=[int(r["gain"]<-.005) for r in riskrows];scores=[r["risk"] for r in riskrows]
    gate={}
    for field in ("gate14","action"):
        harmful=[r for r in sl if r["gain"]<-.005];beneficial=[r for r in sl if r["gain"]>.005]
        gate[field]={"coverage":sum(r[field]=="accept" for r in sl)/max(1,len(sl)),
            "rollback":sum(r[field]=="reject" for r in sl)/max(1,len(sl)),"skip":sum(r[field]=="skip" for r in sl)/max(1,len(sl)),
            "harmful_acceptance":sum(r[field]=="accept" for r in harmful)/len(harmful) if harmful else None,
            "beneficial_nonacceptance":sum(r[field]!="accept" for r in beneficial)/len(beneficial) if beneficial else None}
    report={"site":site,"patients":patient,"slice_candidates":sl,"summary":summary,"gate":gate,
            "candidate_auroc":float(roc_auc_score(y,scores)) if len(set(y))==2 else None,
            "candidate_auprc":float(average_precision_score(y,scores)) if len(set(y))==2 else None,
            "slice_negative_transfer":{str(t):sum(r["gain"]<-t for r in sl)/max(1,len(sl)) for t in (0,.005,.01,.02)}}
    write_once(root/"evaluation.json",report);seal(root/"evaluation.json",ident)

def frozen(runid,site,seed,epochs):
    p=get_paths();root=root_for(runid,site,"frozen");root.mkdir(parents=True,exist_ok=True)
    tr,va,te=read_splits(site);x=artifact_record("frozen_B0_B8",site,tr,va,p.medsam_checkpoint,PREPROCESS,{"epochs":epochs,"runner":sha256(p.project_root/"scripts/run_outer_lovo_folds.py"),"code_sha256":code_identity()},seed)
    x["target_images"]=digest(records_identity(target_image_records(te),labeled=False))
    write_once(root/"identity.json",x)
    if (root/"complete.json").exists():verify_artifact(root/"complete.json",x);verify_files(root,read_json(root/"complete.json"));return
    # Legacy loop is only run in a fresh fold namespace; partial artifacts cannot be trusted automatically.
    if (root/"started.json").exists():raise RuntimeError("Interrupted legacy fold: retain files; use a new run ID for this site or explicitly quarantine this incomplete folder")
    d=root/"splits"/"prostate"/f"lovo_{site}";d.mkdir(parents=True)
    for name,rows in zip(("source_train","source_val","target_test"),(tr,va,te)):
        with open(d/f"{name}_volumes.csv","w",newline="") as f:
            fields=["patient_id","vendor","center","phase","image_path","label_path","phase_index","has_label"]
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for r in rows:w.writerow({"patient_id":r["patient_id"],"vendor":r["site"],"center":r["site"],"phase":"3D","image_path":r["image_path"],"label_path":r["label_path"],"phase_index":0,"has_label":"True"})
    env=os.environ.copy()
    for k,v in {"SPLITS_DIR":root/"splits","CHECKPOINTS_DIR":root/"checkpoints","RESULTS_DIR":root/"results","EMBEDDINGS_DIR":root/"embeddings"}.items():env["SAFE_MEDSAM_"+k]=str(v)
    env["SAFE_MEDSAM_ISOLATED_FROZEN"]="1"
    write_once(root/"started.json",{"start":now()})
    subprocess.run([sys.executable,str(p.project_root/"scripts/run_outer_lovo_folds.py"),"--sites",site,"--seed",str(seed),"--epochs",str(epochs)],env=env,check=True)
    summary=root/"results"/"outer_folds"/f"fold_{site}"/"fold_summary.json"
    if not summary.exists():raise RuntimeError("Missing frozen summary")
    paths=[q for folder in ("checkpoints","results","splits") for q in (root/folder).rglob("*") if q.is_file()]
    record_files(root,root/"complete.json",x,paths)
