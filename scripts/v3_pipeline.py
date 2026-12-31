#!/usr/bin/env python
"""Run from the preserved V3 copy using the existing WSL environment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,shutil
from configs.paths import get_paths
from src.v3.integrity import SITES,verify_baseline,sha256,read_json,write_once
from src.v3 import run
def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("preflight","prepare","frozen","train","calibrate","infer","deploy","evaluate","aggregate"))
    p.add_argument("--run-id",default="v3-001");p.add_argument("--baseline-run-id",default="frozen-001")
    p.add_argument("--sites",nargs="+",choices=SITES,default=list(SITES));p.add_argument("--epochs",type=int,default=12);p.add_argument("--seed",type=int,default=42)
    a=p.parse_args();paths=get_paths()
    if a.stage=="preflight":
        import torch,nibabel,skimage,sklearn
        print("Python",sys.executable,"Torch",torch.__version__,"CUDA",torch.cuda.is_available())
        if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        print("GPU",torch.cuda.get_device_name(0),"memory",torch.cuda.mem_get_info())
        print("Free GiB",shutil.disk_usage(paths.project_root).free/1024**3)
        if shutil.disk_usage(paths.project_root).free<12*1024**3:raise RuntimeError("Insufficient free space (12 GiB minimum)")
        if not paths.medsam_repo.is_dir() or not paths.medsam_checkpoint.is_file():raise FileNotFoundError("MedSAM repository/checkpoint missing")
        print("Foundation SHA256",sha256(paths.medsam_checkpoint))
        b=verify_baseline(paths.project_root);print("Preserved baseline",b)
        if b["changed"]:raise RuntimeError("Preserved files changed")
        from src.v3.data import image_volume,label_volume
        for site in a.sites:
            tr,va,te=run.read_splits(site)
            for r in tr+va:
                _,can,_=image_volume(r);label_volume(r,can)
            print(site,len(tr),len(va),len(te),"source geometry verified")
        return
    if a.stage=="aggregate":
        out=paths.project_root/"runs"/"v3"/a.run_id
        reports={s:read_json(out/s/"evaluation.json")["summary"] for s in a.sites}
        write_once(out/"cross_site_summary.json",reports);return
    for site in a.sites:
        root=run.root_for(a.run_id,site)
        if a.stage=="prepare":run.prepare(root,site,a.seed,a.epochs)
        elif a.stage=="frozen":
            if site=="HK":raise ValueError("HK historical exploratory result preserved")
            run.frozen(a.run_id,site,a.seed,a.epochs)
        elif a.stage=="train":run.source_stage(root,site)
        elif a.stage=="calibrate":run.calibrate(root,site)
        elif a.stage=="infer":run.infer(root,site,a.baseline_run_id)
        elif a.stage=="deploy":run.infer(root,site,a.baseline_run_id,True)
        elif a.stage=="evaluate":run.evaluate(root,site)
if __name__=="__main__":main()
