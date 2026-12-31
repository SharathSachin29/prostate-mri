"""Standard-library integrity helpers. Missing provenance is an error, not a cache hit."""
from __future__ import annotations
import csv, hashlib, json, os, platform, re, tempfile
from datetime import datetime, timezone
from pathlib import Path

SITES = ("HK", "BIDMC", "BMC", "I2CVB", "RUNMC", "UCL")
IMAGE_FIELDS = {"patient_id", "site", "image_path"}
LABEL_FIELDS = {"patient_id", "site", "image_path", "label_path"}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp=tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(data,f,indent=2,allow_nan=False); f.write("\n")
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def write_once(path, data):
    path=Path(path)
    if path.exists():
        if read_json(path)!=data: raise ValueError(f"immutable file differs: {path}")
    else: write_json(path,data)

def safe_id(value):
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9_-]+",value):
        raise ValueError(f"Invalid identifier {value!r}")
    return value

def read_rows(path):
    with open(path,newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))

def verify_splits(train,val,target,site):
    if site not in SITES: raise ValueError(site)
    seen=set(); seen_images=set()
    for name,rows in (("source_train",train),("source_val",val),("target",target)):
        if not rows: raise ValueError(f"Empty {name}")
        for r in rows:
            pid=safe_id(r["patient_id"]); s=r.get("site",r.get("vendor"))
            if s not in SITES or (s==site)!=(name=="target"): raise ValueError(f"Site leakage {name}: {pid}")
            # IDs and paths must both be disjoint.
            ip=str(Path(r["image_path"]).resolve())
            if pid in seen or ip in seen_images: raise ValueError(f"Patient/image overlap: {pid}")
            seen.add(pid); seen_images.add(ip)
    return True

def target_image_records(rows):
    """Only whitelist image fields: no annotation-derived metadata is retained."""
    return [{"patient_id":safe_id(r["patient_id"]), "site":safe_id(r.get("site",r.get("vendor"))),
             "image_path":str(r["image_path"])} for r in rows]

def validate_target(rows,site):
    if not rows: raise ValueError("Empty target image manifest")
    ids=set(); images=set()
    for r in rows:
        if set(r)!=IMAGE_FIELDS or r["site"]!=site: raise ValueError("Target schema/site violation")
        pid=safe_id(r["patient_id"]); ip=str(Path(r["image_path"]).resolve())
        if pid in ids or ip in images: raise ValueError("Duplicate target")
        ids.add(pid);images.add(ip)
    return rows

def records_identity(rows, labeled=True):
    # Hash actual data, not just manifest paths. Called only on source or image-only target records.
    fields=("image_path","label_path") if labeled else ("image_path",)
    return [{"patient_id":r["patient_id"],"site":r["site"],**{k:sha256(r[k]) for k in fields}}
            for r in sorted(rows,key=lambda r:r["patient_id"])]

def software_versions():
    import importlib.metadata
    v={"python":platform.python_version()}
    for pkg in ("torch","numpy","scipy","nibabel","scikit-learn","scikit-image","opencv-python"):
        try:v[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:v[pkg]=None
    return v

def artifact_record(kind, site, train, val, foundation, preprocessing, config, seed):
    return {"schema":3,"kind":kind,"held_out":site,
            "source_sites":sorted({r["site"] for r in train+val}),
            "source_train_patients":sorted(r["patient_id"] for r in train),
            "source_val_patients":sorted(r["patient_id"] for r in val),
            "train_manifest_sha256":digest(train),"val_manifest_sha256":digest(val),
            "source_content_sha256":digest(records_identity(train)+records_identity(val)),
            "foundation_sha256":sha256(foundation),"preprocessing_sha256":digest(preprocessing),
            "configuration":config,"seed":seed,"software":software_versions()}

def sidecar(path):return Path(str(path)+".provenance.json")

def seal(path, expected):
    path=Path(path)
    write_json(sidecar(path),{"identity":expected,"artifact_sha256":sha256(path),"created_at":now()})

def verify_artifact(path, expected):
    path=Path(path)
    if not path.is_file() or not sidecar(path).is_file():raise ValueError(f"Missing/legacy artifact: {path}")
    r=read_json(sidecar(path))
    if r.get("identity")!=expected or r.get("artifact_sha256")!=sha256(path):
        raise ValueError(f"Incompatible or corrupted artifact: {path}")
    return path

def verify_baseline(root):
    root=Path(root); inv=read_json(root/"v3_baseline_inventory.json")
    protected=[]; changed=[]
    for r in inv["files"]:
        if r["excluded"]:continue
        p=r["path"]
        if p.startswith(("checkpoints/","results/","backups/","data/splits/","frontend/")):
            protected.append(p)
            f=root/p
            if not f.is_file() or sha256(f)!=r["sha256"]:changed.append(p)
    return {"protected_count":len(protected),"changed":changed}
