"""Interpretable source-only risk calibration and conservative fallback policy."""
from __future__ import annotations
import math,random
from collections import defaultdict
FEATURES=("quality_delta","locator_conf","box_neighbor_iou","prompt_disagreement","entropy_delta",
          "area_change","disagreement","drift","gradient_norm")
GROUPS=(("drift",),("entropy_delta","prompt_disagreement","disagreement"),
        ("quality_delta","locator_conf","box_neighbor_iou","entropy_delta","area_change","disagreement"),
        FEATURES)

def validate_source_rows(rows,held_out):
    if not rows:raise ValueError("Empty calibration dataset")
    patient_site={}
    for r in rows:
        if r["site"]==held_out:raise ValueError("Held-out site in risk training")
        if not r.get("patient_id") or not math.isfinite(r["gain"]):raise ValueError("Invalid calibration row")
        old=patient_site.setdefault(r["patient_id"],r["site"])
        if old!=r["site"]:raise ValueError("Patient appears across sites")
        if not all(math.isfinite(r["features"][f]) for f in FEATURES):raise ValueError("Invalid feature")

def score(features,config):
    if not config.get("enabled"):return None
    z=config["intercept"]+sum(w*(features[k]-m)/s for k,m,s,w in
         zip(config["features"],config["mean"],config["scale"],config["coef"]))
    return 1/(1+math.exp(-max(-50.,min(50.,z))))

def decide(features,catastrophic,config,*,preflight=False):
    if not config.get("enabled"):return "skip","unvalidated_risk"
    if preflight:return "accept","candidate_permitted"
    if catastrophic:return "reject","catastrophic"
    r=score(features,config)
    if r is None or not math.isfinite(r):return "reject","invalid_score"
    return ("accept","low_risk") if r<=config["threshold"] else ("reject","high_risk")

def matched_random(actions,seed):
    """Same realized acceptance count as comparison gate, using only decisions (no labels)."""
    n=len(actions);k=sum(a=="accept" for a in actions)
    ids=set(random.Random(seed).sample(range(n),k))
    return ["accept" if i in ids else "reject" for i in range(n)]

def fit_risk(rows,held_out):
    # ML code intentionally evaluated locally in WSL only.
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score,average_precision_score
    from scipy.stats import spearmanr
    validate_source_rows(rows,held_out)
    gains=np.array([r["gain"] for r in rows]);labels=(gains<-.005).astype(int)
    sites=np.array([r["site"] for r in rows]);pids=np.array([r["patient_id"] for r in rows])
    weights=np.array([1/sum(pids==p) for p in pids]);audit=[];models=[]
    if len(set(sites))<3 or len(set(labels))<2:return {"enabled":False,"reason":"insufficient_sites_or_labels","audit":[]}
    def fit(x,y,w):
        sc=StandardScaler().fit(x,sample_weight=w)
        lr=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(x),y,sample_weight=w)
        return sc,lr
    diagnostic=[]
    for f in FEATURES:
        x=np.array([r["features"][f] for r in rows])
        auc=float(roc_auc_score(labels,x));ap=float(average_precision_score(labels,x))
        rho=float(spearmanr(x,gains).statistic)
        site_diag={str(site):float(roc_auc_score(labels[sites==site],x[sites==site])) for site in sorted(set(sites)) if len(set(labels[sites==site]))==2}
        redundancy={}
        for other in FEATURES:
            if other==f:continue
            corr=float(spearmanr(x,[r["features"][other] for r in rows]).statistic)
            redundancy[other]=corr if np.isfinite(corr) else None
        diagnostic.append({"feature":f,"raw_auroc":auc,"raw_auprc":ap,"spearman":rho if np.isfinite(rho) else None,"site_auc":site_diag,"redundancy_spearman":redundancy})
    for group in GROUPS:
        x=np.array([[r["features"][f] for f in group] for r in rows])
        oof=np.full(len(rows),np.nan);per_site={}
        for site in sorted(set(sites)):
            tr=sites!=site;va=~tr
            if len(set(labels[tr]))<2:continue
            sc,lr=fit(x[tr],labels[tr],weights[tr])
            oof[va]=lr.predict_proba(sc.transform(x[va]))[:,1]
            if len(set(labels[va]))==2:per_site[str(site)]=float(roc_auc_score(labels[va],oof[va]))
        if not np.isfinite(oof).all() or len(per_site)<2:continue
        auc=float(roc_auc_score(labels,oof,sample_weight=weights));ap=float(average_precision_score(labels,oof,sample_weight=weights))
        curves=[]
        for coverage in (.25,.5,.75,.9):
            th=float(np.quantile(oof,coverage));ace=oof<=th
            gain=float(np.average(gains*ace,weights=weights))
            harm=float(np.average((gains<-.005)*ace,weights=weights))
            curves.append({"coverage":float(ace.mean()),"threshold":th,"net_gain":gain,"material_harm_rate":harm})
        audit.append({"features":list(group),"auroc":auc,"auprc":ap,"site_auc":per_site,"curve":curves})
        # Prespecified conservative gate: even positive source-only gain must beat never adapting.
        # These are exploratory calibration criteria, not a guarantee on target data.
        valid=[c for c in curves if c["net_gain"]>0 and c["material_harm_rate"]<float(np.average(labels,weights=weights))*c["coverage"]]
        if auc>=.65 and min(per_site.values())>=.50 and valid:
            c=max(valid,key=lambda r:r["net_gain"]);models.append((auc,c,group,x))
    if not models:return {"enabled":False,"reason":"source_oof_gate_criteria_failed","audit":audit,"feature_audit":diagnostic}
    auc,c,group,x=max(models,key=lambda m:(m[0],m[1]["net_gain"]))
    sc,lr=fit(x,labels,weights)
    return {"enabled":True,"features":list(group),"mean":sc.mean_.tolist(),"scale":sc.scale_.tolist(),
            "coef":lr.coef_[0].tolist(),"intercept":float(lr.intercept_[0]),"threshold":c["threshold"],
            "source_oof_auc":auc,"audit":audit,"feature_audit":diagnostic}
