"""Isolated V4 LOSO pipeline runner. Never modifies V1, V2, or V3 artifacts."""
from __future__ import annotations

import copy
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from configs.paths import get_paths
from src.v3.data import dice, image_volume, label_volume, metrics, save_mask
from src.v3.geometry import box_iou
from src.v3.integrity import (
    SITES,
    artifact_record,
    digest,
    now,
    read_json,
    records_identity,
    safe_id,
    seal,
    sha256,
    sidecar,
    software_versions,
    target_image_records,
    validate_target,
    verify_artifact,
    verify_splits,
    write_json,
    write_once,
)
from src.v3.locator import make_locator
from src.v3.risk import decide, matched_random, score
from src.v3.run import PREPROCESS, RANDOM_SEEDS, box_neighbors, read_splits
from src.v3.tta import V3TTAConfig, baseline_mask, candidate
from src.v4.cache import UnionEmbeddingCache
from src.v4.risk import fit_risk_v4
from src.v4.train import (
    _preload_adapter_vols_v4,
    build_oof_train_boxes,
    predict_locator_v4,
    train_adapters_v4,
    train_locators_v4,
    train_one_adapter_v4,
)
from src.v4.tta_select import select_tta_config_v4

V4_MODES = (
    "B0_V4BOX",
    "L0_REFERENCE",
    "LOC",
    "LOC_ONLY_IMPROVEMENT",
    "B9",
    "B10",
    "B11",
    "B11_ENT",
    "B11_CONS",
    "B11_NO_ROI",
    "B11_NO_ANCHOR",
    "B12",
    "B13",
    "B14",
    "B15",
)


def v4_root_for(runid: str, site: str) -> Path:
    return get_paths().project_root / "runs" / "v4" / safe_id(runid) / safe_id(site)


def v4_code_identity() -> str:
    p = get_paths().project_root
    files = (
        [p / "configs/paths.py", p / "scripts/v4_pipeline.py"]
        + sorted((p / "src/v4").glob("*.py"))
        + sorted((p / "src/v3").glob("*.py"))
        + sorted((p / "src/models").glob("*.py"))
        + sorted((p / "src/preprocessing").glob("*.py"))
        + sorted((p / "src/adaptation").glob("*.py"))
    )
    return digest({str(x.relative_to(p)): sha256(x) for x in sorted(set(files))})


def make_union_cache(model, device, foundation_sha: str) -> UnionEmbeddingCache:
    home = Path.home()
    ro = [
        home / "projects/MedSAM-TTA/research_data/v3_embeddings/v3-003/HK",
        home / "projects/MedSAM-TTA/research_data/v3_embeddings/v3-003/BIDMC",
    ]
    miss = home / "projects/MedSAM-TTA/research_data/v4_embeddings/missing_fill"
    return UnionEmbeddingCache(ro, miss, foundation_sha, model=model, device=device)


def v4_foundation(seed: int = 42, bottleneck_dim: int = 64):
    from src.models.adapters import SafeMedSAMModel
    from src.models.medsam_loader import load_medsam_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    m = SafeMedSAMModel(load_medsam_model(freeze_all=True), bottleneck_dim=bottleneck_dim)
    return m, next(m.parameters()).device


def prepare(root: Path, site: str, seed: int = 42, epochs: int = 12, modes: str = "all") -> None:
    p = get_paths()
    tr, va, te = read_splits(site)
    root.mkdir(parents=True, exist_ok=True)
    target = target_image_records(te)
    validate_target(target, site)
    mode_list = ("oracle_perturbed", "noisy", "predicted_oof", "mix_robust") if modes == "all" else tuple(modes.split(","))
    ident = artifact_record(
        "fold_v4", site, tr, va, p.medsam_checkpoint, PREPROCESS,
        {"epochs": epochs, "modes": list(mode_list), "code_sha256": v4_code_identity(), "schema": 4},
        seed,
    )
    target_hash = digest(records_identity(target, labeled=False))
    for name, val in (
        ("source_train", tr),
        ("source_val", va),
        ("target_images", target),
        ("evaluation_labels", te),
        ("identity", ident),
        ("target_identity", {"manifest": digest(target), "content": target_hash}),
    ):
        write_once(root / f"{name}.json", val)
    print(f"V4 prepared {site}: train={len(tr)} val={len(va)} test={len(te)} modes={mode_list}", flush=True)


def _load_identity(root: Path):
    x = read_json(root / "identity.json")
    if x["foundation_sha256"] != sha256(get_paths().medsam_checkpoint):
        raise ValueError("Foundation SHA changed")
    if x["software"] != software_versions():
        raise ValueError("Software versions changed")
    return x


def _load_source(root: Path, site: str):
    x = _load_identity(root)
    tr = read_json(root / "source_train.json")
    va = read_json(root / "source_val.json")
    if any(r["site"] == site for r in tr + va):
        raise ValueError("Site leakage in source manifests")
    return x, tr, va


def fill_missing_embeddings(sites: List[str]) -> Dict:
    """One-time encode of the 67 slices missing from the v3-003 HK U BIDMC cache union."""
    fsha = sha256(get_paths().medsam_checkpoint)
    m, dev = v4_foundation(42)
    cache = make_union_cache(m, dev, fsha)
    seen = set()
    for site in sites:
        tr, va, te = read_splits(site)
        for r in tr + va + te:
            if r["patient_id"] in seen:
                continue
            seen.add(r["patient_id"])
            _, _, v = image_volume(r)
            ih = sha256(r["image_path"])
            for z in range(v.shape[2]):
                cache._find_verified(r, v, z, ih) or cache.get(r, v, z, ih, allow_encode=True)
    print("Union cache fill stats:", cache.stats, flush=True)
    return cache.stats


def train_stage(root: Path, site: str) -> None:
    x, tr, va = _load_source(root, site)
    done = root / "training_complete.json"
    if done.exists():
        verify_artifact(done, x)
        return
    modes = tuple(x["configuration"]["modes"])
    m, dev = v4_foundation(x["seed"], bottleneck_dim=64)
    cache = make_union_cache(m, dev, x["foundation_sha256"])
    locs, lsel = train_locators_v4(root, tr, va, dev, x, x["seed"])
    asel = train_adapters_v4(root, m, cache, tr, va, dev, x, x["configuration"]["epochs"], x["seed"], locs, lsel, modes=modes)
    files = (
        sorted(root.glob("*.pth"))
        + sorted(root.glob("*.pth.provenance.json"))
        + [root / "locator_selection.json", root / "adapter_selection.json"]
    )
    if (root / "oof_train_boxes.json").exists():
        files.append(root / "oof_train_boxes.json")
    obj = {str(p.relative_to(root)): sha256(p) for p in files}
    obj["_cache_stats"] = cache.stats
    write_once(done, obj)
    seal(done, x)
    print(f"V4 train complete {site}: loc={lsel['selected']} adapter={asel['selected_mode']} cache={cache.stats}", flush=True)


def _load_trained(root: Path, x: dict, m, dev):
    verify_artifact(root / "training_complete.json", x)
    ls = read_json(root / "locator_selection.json")
    ads = read_json(root / "adapter_selection.json")

    def ld(p: Path):
        side = read_json(sidecar(p))
        ident = side["identity"]
        if any(ident.get(k) != v for k, v in x.items() if k != "kind"):
            raise ValueError(f"Wrong fold checkpoint: {p}")
        return torch.load(verify_artifact(p, ident), map_location=dev, weights_only=True)

    locs = {}
    for spec in (ls["L0"], ls["selected"]):
        v = spec["variant"]
        if v not in locs:
            loc = make_locator(v).to(dev)
            loc.load_state_dict(ld(root / f"locator_{v}.pth"))
            loc.eval()
            locs[v] = loc
    m.restore_adapter_state(ld(root / f"adapter_{ads['selected_mode']}.pth"))
    oracle_state = ld(root / "adapter_oracle_perturbed.pth") if (root / "adapter_oracle_perturbed.pth").is_file() else m.snapshot_adapter_state()
    return locs, ls, ads, oracle_state


def tta_grid():
    return [
        V3TTAConfig(steps=s, lr=lr, lambda_c=c, lambda_r=0.01 if c else 0.001)
        for s in (1, 3) for lr in (5e-5, 1e-4, 5e-4) for c in (0.0, 1.0)
    ]


def calibrate_stage(root: Path, site: str) -> None:
    x, tr, va = _load_source(root, site)
    out = root / "calibration.json"
    if out.exists():
        verify_artifact(out, x)
        return
    m, dev = v4_foundation(x["seed"], bottleneck_dim=64)
    locs, ls, ads, _ = _load_trained(root, x, m, dev)
    spec = ls["selected"]
    loc = locs[spec["variant"]]
    cache = make_union_cache(m, dev, x["foundation_sha256"])
    cfgs = tta_grid()
    data = [[] for _ in cfgs]
    for r in va:
        _, can, v = image_volume(r)
        g = label_volume(r, can)
        ih = sha256(r["image_path"])
        boxes, conf, _, _ = predict_locator_v4(loc, v, spec["variant"], spec["threshold"], dev, recover=spec["recover"])
        for z, b in enumerate(boxes):
            if not b:
                continue
            e = cache.get(r, v, z, ih)
            for k, c in enumerate(cfgs):
                res = candidate(m, e, b, v.shape[:2], c, x["seed"] + z, conf[z], box_neighbors(boxes, z))
                gain = dice(res["candidate"], g[:, :, z]) - dice(res["base"], g[:, :, z])
                data[k].append({
                    "patient_id": r["patient_id"], "site": r["site"], "z": z,
                    "gain": gain, "features": res["features"], "catastrophic": res["catastrophic"],
                })
        print(f"V4 cal {site} {r['patient_id']}", flush=True)

    sel = select_tta_config_v4(cfgs, data, min_gain=0.0)
    rows = data[sel["best_active_index"]]
    risk = fit_risk_v4(rows, site, class_weight="balanced")
    q = [
        float(np.quantile([r["features"]["locator_conf"] for r in rows], 0.05)),
        float(np.quantile([r["features"]["locator_conf"] for r in rows], 0.95)),
    ]
    ent_cands = []
    for quant in (0.25, 0.50, 0.75, 1.0):
        th = float(np.quantile([r["features"]["entropy_delta"] for r in rows], quant))
        vals = [{**r, "gain": r["gain"] if r["features"]["entropy_delta"] <= th else 0.0} for r in rows]
        by_p = {}
        for rv in vals:
            by_p.setdefault(rv["patient_id"], []).append(0.0 if rv["catastrophic"] else rv["gain"])
        ent_cands.append((float(np.mean([np.mean(vs) for vs in by_p.values()])), th))
    eth = max(ent_cands)[1]
    write_once(root / "source_candidate_rows.json", rows)
    payload = {
        "schema": 4,
        "config": sel["best_active_config"],
        "effective_deploy_config": sel["effective_deploy_config"],
        "source_tta_beneficial": sel["source_tta_beneficial"],
        "selection_reason": sel["selection_reason"],
        "risk": risk,
        "confidence_range": q,
        "entropy_threshold": eth,
        "grid": sel["grid"],
        "training_marker_sha256": sha256(root / "training_complete.json"),
        "source_rows_sha256": sha256(root / "source_candidate_rows.json"),
    }
    write_once(out, payload)
    seal(out, x)
    print(f"V4 cal done {site}: beneficial={sel['source_tta_beneficial']} best_gain={sel['best_active_source_gain']:+.5f} risk_enabled={risk['enabled']} oof={risk.get('source_oof_auc')} site_mean={risk.get('source_site_mean_auc')}", flush=True)


def infer_stage(root: Path, site: str) -> None:
    """Strictly label-free target inference (never reads evaluation_labels.json)."""
    x = _load_identity(root)
    target = validate_target(read_json(root / "target_images.json"), site)
    ti = read_json(root / "target_identity.json")
    if ti != {"manifest": digest(target), "content": digest(records_identity(target, labeled=False))}:
        raise ValueError("Target identity changed")
    cal = read_json(verify_artifact(root / "calibration.json", x))
    ident = {"fold": x, "target": ti, "calibration": sha256(root / "calibration.json")}
    m, dev = v4_foundation(x["seed"], bottleneck_dim=64)
    b0_state = m.snapshot_adapter_state()
    locs, ls, ads, oracle_state = _load_trained(root, x, m, dev)
    main_state = m.snapshot_adapter_state()
    spec = ls["selected"]
    l0 = ls["L0"]
    cache = make_union_cache(m, dev, x["foundation_sha256"])

    cfg = V3TTAConfig(**cal["config"])
    cfg_ent = V3TTAConfig(steps=cfg.steps, lr=cfg.lr, lambda_e=1.0, lambda_c=0.0, lambda_r=cfg.lambda_r, roi=cfg.roi, seed=cfg.seed)
    cfg_cons = V3TTAConfig(steps=cfg.steps, lr=cfg.lr, lambda_e=0.0, lambda_c=1.0, lambda_r=cfg.lambda_r, roi=cfg.roi, seed=cfg.seed)
    cfg_noroi = V3TTAConfig(steps=cfg.steps, lr=cfg.lr, lambda_e=cfg.lambda_e, lambda_c=cfg.lambda_c, lambda_r=cfg.lambda_r, roi=False, seed=cfg.seed)
    cfg_noanc = V3TTAConfig(steps=cfg.steps, lr=cfg.lr, lambda_e=cfg.lambda_e, lambda_c=cfg.lambda_c, lambda_r=0.0, roi=cfg.roi, seed=cfg.seed)
    old = V3TTAConfig(steps=3, lr=5e-4, lambda_r=0.0, roi=False)

    out = root / "predictions"
    out.mkdir(exist_ok=True)
    write_once(out / "identity.json", ident)
    methods = V4_MODES + tuple(f"B13_{s}" for s in RANDOM_SEEDS)
    tta_ben = bool(cal.get("source_tta_beneficial", True))

    for r in target:
        pid = r["patient_id"]
        pd = out / pid
        pd.mkdir(exist_ok=True)
        done = pd / "complete.json"
        if done.exists():
            verify_artifact(done, ident)
            continue
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(dev)
        img, can, v = image_volume(r)
        ih = sha256(r["image_path"])
        boxes, conf, status, coarse = predict_locator_v4(locs[spec["variant"]], v, spec["variant"], spec["threshold"], dev, recover=spec["recover"])
        l0boxes = predict_locator_v4(locs[l0["variant"]], v, l0["variant"], l0["threshold"], dev, recover=l0["recover"])[0]
        masks = {k: np.zeros(v.shape, dtype=bool) for k in methods}
        masks["LOC"] = coarse
        logs, eligible = [], []
        hw = v.shape[:2]

        for z, b in enumerate(boxes):
            info = {
                "z": z, "box": list(b) if b else None,
                "L0_box": list(l0boxes[z]) if l0boxes[z] else None,
                "status": status[z], "confidence": conf[z],
                "action": "skip", "reason": "no_box", "risk": None,
            }
            if l0boxes[z]:
                m.restore_adapter_state(oracle_state)
                masks["L0_REFERENCE"][:, :, z] = baseline_mask(m, cache.get(r, v, z, ih), l0boxes[z], hw)
                m.restore_adapter_state(main_state)
            if not b:
                logs.append(info)
                continue
            e = cache.get(r, v, z, ih)
            m.restore_adapter_state(b0_state)
            masks["B0_V4BOX"][:, :, z] = baseline_mask(m, e, b, hw)
            m.restore_adapter_state(oracle_state)
            masks["LOC_ONLY_IMPROVEMENT"][:, :, z] = baseline_mask(m, e, b, hw)
            m.restore_adapter_state(main_state)

            base = baseline_mask(m, e, b, hw)
            masks["B9"][:, :, z] = base
            masks["B15"][:, :, z] = base
            nb_iou = box_neighbors(boxes, z)
            masks["B10"][:, :, z] = candidate(m, e, b, hw, old, x["seed"] + z, conf[z], nb_iou)["candidate"]
            masks["B11_ENT"][:, :, z] = candidate(m, e, b, hw, cfg_ent, x["seed"] + z, conf[z], nb_iou)["candidate"]
            masks["B11_CONS"][:, :, z] = candidate(m, e, b, hw, cfg_cons, x["seed"] + z, conf[z], nb_iou)["candidate"]
            masks["B11_NO_ROI"][:, :, z] = candidate(m, e, b, hw, cfg_noroi, x["seed"] + z, conf[z], nb_iou)["candidate"]
            masks["B11_NO_ANCHOR"][:, :, z] = candidate(m, e, b, hw, cfg_noanc, x["seed"] + z, conf[z], nb_iou)["candidate"]
            res = candidate(m, e, b, hw, cfg, x["seed"] + z, conf[z], nb_iou)
            cand, f = res["candidate"], res["features"]
            action, reason = decide(f, res["catastrophic"], cal["risk"])
            masks["B11"][:, :, z] = cand
            masks["B12"][:, :, z] = cand if not res["catastrophic"] and f["entropy_delta"] <= cal["entropy_threshold"] else base
            masks["B14"][:, :, z] = cand if action == "accept" else base
            eligible.append(z)
            reliable = (
                tta_ben
                and cal["risk"].get("enabled", False)
                and cal["confidence_range"][0] <= conf[z] <= cal["confidence_range"][1]
                and status[z] == "detected"
            )
            action15 = action if reliable else "skip"
            reason15 = reason if reliable else ("no_tta_nonpositive_source_gain" if not tta_ben else "source_preflight_skip")
            if action15 == "accept":
                masks["B15"][:, :, z] = cand
            info.update(
                action=action15, reason=reason15, gate14=action,
                features=f, risk=score(f, cal["risk"]),
                candidate_evaluated=True, catastrophic=res["catastrophic"], adapt_sec=res["adapt_sec"],
            )
            logs.append(info)

        acts = [logs[z]["gate14"] for z in eligible]
        for seed in RANDOM_SEEDS:
            key = f"B13_{seed}"
            masks[key] = masks["B9"].copy()
            for z, a in zip(eligible, matched_random(acts, seed)):
                if a == "accept":
                    masks[key][:, :, z] = masks["B11"][:, :, z]
        masks["B13"] = masks[f"B13_{RANDOM_SEEDS[0]}"].copy()

        paths = []
        for k, arr in masks.items():
            p = pd / f"{k}.nii.gz"
            save_mask(p, arr, img, can)
            paths.append(p)
        torch.cuda.synchronize(dev)
        log_p = pd / "decisions.json"
        write_json(log_p, {
            "patient_id": pid, "site": site, "slices": logs,
            "spacing": [float(t) for t in can.header.get_zooms()[:3]],
            "runtime_sec": time.perf_counter() - t0,
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(dev)),
            "parameters": m.parameter_summary(),
            "locator_parameters": sum(p.numel() for p in locs[spec["variant"]].parameters()),
        })
        obj = {str(p.relative_to(pd)): sha256(p) for p in paths + [log_p]}
        write_once(done, obj)
        seal(done, ident)
        print(f"V4 infer {site} {pid} ({time.perf_counter()-t0:.1f}s)", flush=True)

    obj = {
        str(p.relative_to(out)): sha256(p)
        for r in target
        for p in (out / r["patient_id"] / "complete.json", sidecar(out / r["patient_id"] / "complete.json"))
    }
    write_once(out / "complete.json", obj)
    seal(out / "complete.json", ident)


def evaluate_stage(root: Path, site: str) -> None:
    import nibabel as nib
    from sklearn.metrics import average_precision_score, roc_auc_score

    out = root / "predictions"
    ident = read_json(out / "identity.json")
    verify_artifact(out / "complete.json", ident)
    target = validate_target(read_json(root / "target_images.json"), site)
    records = read_json(root / "evaluation_labels.json")
    if target_image_records(records) != target:
        raise ValueError("Evaluation manifest mismatch")

    patient, sl = [], []
    fg_tot = hit_tot = fp_tot = 0
    all_bious, all_covs = [], []
    for r in records:
        pd = out / r["patient_id"]
        _, can, _ = image_volume(r)
        g = label_volume(r, can)
        spacing = can.header.get_zooms()[:3]
        preds = {}
        for p in sorted(pd.glob("*.nii.gz")):
            n = nib.as_closest_canonical(nib.load(p))
            if n.shape != can.shape or not np.allclose(n.affine, can.affine, atol=1e-4, rtol=0):
                raise ValueError("Prediction geometry mismatch")
            preds[p.name[:-7]] = n.get_fdata(dtype=np.float32) > 0
        dec = read_json(pd / "decisions.json")
        oracle = preds["B9"].copy()
        for l in dec["slices"]:
            z = l["z"]
            gt = g[:, :, z]
            b = tuple(l["box"]) if l["box"] else None
            if gt.any():
                fg_tot += 1
                if b is not None:
                    hit_tot += 1
                    from src.preprocessing.nifti_utils import compute_oracle_box_from_mask
                    gtb = compute_oracle_box_from_mask(gt)
                    all_bious.append(box_iou(gtb, b) if gtb else 0.0)
                    all_covs.append(float(gt[b[1]:b[3], b[0]:b[2]].sum() / gt.sum()))
                else:
                    all_bious.append(0.0)
                    all_covs.append(0.0)
            elif b is not None:
                fp_tot += 1
            if l.get("candidate_evaluated"):
                gain = dice(preds["B11"][:, :, z], gt) - dice(preds["B9"][:, :, z], gt)
                if gain > 0:
                    oracle[:, :, z] = preds["B11"][:, :, z]
                sl.append({
                    "patient_id": r["patient_id"], "z": z, "gain": gain,
                    "risk": l["risk"], "action": l["action"], "gate14": l["gate14"], "features": l["features"],
                })
        preds["ORACLE_RETROSPECTIVE"] = oracle
        patient.append({
            "patient_id": r["patient_id"],
            "methods": {k: metrics(a, g, spacing) for k, a in preds.items()},
            "runtime_sec": dec["runtime_sec"],
            "adaptation_sec": sum(l.get("adapt_sec", 0.0) for l in dec["slices"]),
            "peak_gpu_bytes": dec["peak_gpu_bytes"],
            "parameters": dec["parameters"],
            "locator_parameters": dec["locator_parameters"],
        })

    summary = {}
    rng = np.random.default_rng(42)
    b9_d = np.array([r["methods"]["B9"]["dice"] for r in patient])
    for k in patient[0]["methods"]:
        rs = [r["methods"][k] for r in patient]
        d = np.array([r["dice"] for r in rs])
        gain = d - b9_d
        idx = rng.integers(0, len(d), size=(10000, len(d)))
        ci = np.quantile(gain[idx].mean(1), [0.025, 0.975])
        hd = [r["hd95"] for r in rs if r["hd95"] is not None]
        tp, fp, fn = sum(r["tp"] for r in rs), sum(r["fp"] for r in rs), sum(r["fn"] for r in rs)
        summary[k] = {
            "patient_macro": {mk: float(np.mean([r[mk] for r in rs])) for mk in ("dice", "iou", "precision", "recall")},
            "micro_dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "hd95_mm": float(np.mean(hd)) if hd else None,
            "undefined_hd95": len(rs) - len(hd),
            "gain_vs_B9": float(gain.mean()),
            "paired_patient_bootstrap_ci": ci.tolist(),
            "negative_transfer": {str(t): float(np.mean(gain < -t)) for t in (0, 0.005, 0.01, 0.02)},
        }

    riskrows = [r for r in sl if r["risk"] is not None]
    y = [int(r["gain"] < -0.005) for r in riskrows]
    scores = [r["risk"] for r in riskrows]
    gate = {}
    for field in ("gate14", "action"):
        harmful = [r for r in sl if r["gain"] < -0.005]
        beneficial = [r for r in sl if r["gain"] > 0.005]
        gate[field] = {
            "coverage": sum(r[field] == "accept" for r in sl) / max(1, len(sl)),
            "rollback": sum(r[field] == "reject" for r in sl) / max(1, len(sl)),
            "skip": sum(r[field] == "skip" for r in sl) / max(1, len(sl)),
            "harmful_acceptance": sum(r[field] == "accept" for r in harmful) / len(harmful) if harmful else None,
            "beneficial_nonacceptance": sum(r[field] != "accept" for r in beneficial) / len(beneficial) if beneficial else None,
        }

    loc_summary = {
        "fg_slices": fg_tot, "hit_slices": hit_tot, "fp_slices": fp_tot,
        "recall": hit_tot / max(1, fg_tot),
        "precision": hit_tot / max(1, hit_tot + fp_tot),
        "mean_box_iou": float(np.mean(all_bious)) if all_bious else 0.0,
        "mean_fg_coverage": float(np.mean(all_covs)) if all_covs else 0.0,
    }
    report = {
        "schema": 4, "site": site, "patients": patient, "slice_candidates": sl,
        "localization": loc_summary, "summary": summary, "gate": gate,
        "candidate_auroc": float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None,
        "candidate_auprc": float(average_precision_score(y, scores)) if len(set(y)) == 2 else None,
        "slice_negative_transfer": {str(t): sum(r["gain"] < -t for r in sl) / max(1, len(sl)) for t in (0, 0.005, 0.01, 0.02)},
    }
    write_once(root / "evaluation.json", report)
    seal(root / "evaluation.json", ident)
    print(f"V4 eval done {site}: loc_rec={loc_summary['recall']:.4f} boxIoU={loc_summary['mean_box_iou']:.4f} B9={summary['B9']['patient_macro']['dice']:.4f} B11={summary['B11']['patient_macro']['dice']:.4f} B15={summary['B15']['patient_macro']['dice']:.4f} AUROC={report['candidate_auroc']}", flush=True)


def param_ablation(root: Path, site: str, dims: Tuple[int, ...] = (16, 32, 128)) -> None:
    """Adapted-parameter ablation reusing cached embeddings and winning prompt mode."""
    x, tr, va = _load_source(root, site)
    ls = read_json(root / "locator_selection.json")
    ads = read_json(root / "adapter_selection.json")
    spec = ls["selected"]
    mode = ads["selected_mode"]
    out_dir = root / "param_ablation"
    out_dir.mkdir(exist_ok=True)
    target = validate_target(read_json(root / "target_images.json"), site)
    eval_recs = read_json(root / "evaluation_labels.json")
    te_by_pid = {r["patient_id"]: r for r in eval_recs}

    results = {}
    for d in dims:
        m, dev = v4_foundation(x["seed"], bottleneck_dim=d)
        cache = make_union_cache(m, dev, x["foundation_sha256"])
        loc = make_locator(spec["variant"]).to(dev)
        side = read_json(sidecar(root / f"locator_{spec['variant']}.pth"))
        loc.load_state_dict(torch.load(root / f"locator_{spec['variant']}.pth", map_location=dev, weights_only=True))
        loc.eval()
        oof = read_json(root / "oof_train_boxes.json") if (root / "oof_train_boxes.json").exists() else None
        tr_it = _preload_adapter_vols_v4(tr, loc, spec, dev, oof_boxes=oof)
        va_it = _preload_adapter_vols_v4(va, loc, spec, dev, oof_boxes=None)
        init = {k: v.detach().cpu().clone() for k, v in m.adapter.state_dict().items()}
        ckpt = out_dir / f"adapter_dim{d}_{mode}.pth"
        val_m = train_one_adapter_v4(ckpt, m, init, mode, tr_it, va_it, cache, dev, x, x["configuration"]["epochs"], x["seed"], bottleneck_dim=d)
        # Evaluate on target (label-free inference, then offline scoring)
        ds, hds = [], []
        for r in target:
            _, can, v = image_volume(r)
            ih = sha256(r["image_path"])
            boxes = predict_locator_v4(loc, v, spec["variant"], spec["threshold"], dev, recover=spec["recover"])[0]
            pred = np.zeros(v.shape, dtype=bool)
            for z, b in enumerate(boxes):
                if b:
                    pred[:, :, z] = baseline_mask(m, cache.get(r, v, z, ih), b, v.shape[:2])
            g = label_volume(te_by_pid[r["patient_id"]], can)
            mt = metrics(pred, g, can.header.get_zooms()[:3])
            ds.append(mt["dice"])
            if mt["hd95"] is not None:
                hds.append(mt["hd95"])
        results[str(d)] = {
            "params": m.parameter_summary(),
            "source_val": val_m,
            "target_dice": float(np.mean(ds)),
            "target_hd95": float(np.mean(hds)) if hds else None,
        }
        print(f"V4 param_ablation {site} dim={d} params={results[str(d)]['params']['adapter_params']} tgt_dice={results[str(d)]['target_dice']:.4f}", flush=True)
    write_json(out_dir / "summary.json", results)


def seed_ablation(root: Path, site: str, seeds: Tuple[int, ...] = (43, 44)) -> None:
    """Additional random seeds for winning prompt mode (seed=42 reused from main run)."""
    x, tr, va = _load_source(root, site)
    ls = read_json(root / "locator_selection.json")
    ads = read_json(root / "adapter_selection.json")
    spec = ls["selected"]
    mode = ads["selected_mode"]
    out_dir = root / "seed_ablation"
    out_dir.mkdir(exist_ok=True)
    target = validate_target(read_json(root / "target_images.json"), site)
    eval_recs = read_json(root / "evaluation_labels.json")
    te_by_pid = {r["patient_id"]: r for r in eval_recs}
    cal = read_json(root / "calibration.json")
    cfg = V3TTAConfig(**cal["config"])

    m, dev = v4_foundation(x["seed"], bottleneck_dim=64)
    cache = make_union_cache(m, dev, x["foundation_sha256"])
    loc = make_locator(spec["variant"]).to(dev)
    loc.load_state_dict(torch.load(root / f"locator_{spec['variant']}.pth", map_location=dev, weights_only=True))
    loc.eval()
    oof = read_json(root / "oof_train_boxes.json") if (root / "oof_train_boxes.json").exists() else None
    tr_it = _preload_adapter_vols_v4(tr, loc, spec, dev, oof_boxes=oof)
    va_it = _preload_adapter_vols_v4(va, loc, spec, dev, oof_boxes=None)
    init_base = {k: v.detach().cpu().clone() for k, v in m.adapter.state_dict().items()}

    results = {}
    for sd in seeds:
        torch.manual_seed(sd)
        init = {k: v.detach().cpu().clone() for k, v in m.adapter.state_dict().items()} if sd != x["seed"] else init_base
        # Re-init fresh adapter for true seed independence
        from src.models.adapters import ResidualBottleneckAdapter
        m.adapter = ResidualBottleneckAdapter(in_channels=256, bottleneck_dim=64).to(dev)
        init = {k: v.detach().cpu().clone() for k, v in m.adapter.state_dict().items()}
        ckpt = out_dir / f"adapter_{mode}_seed{sd}.pth"
        val_m = train_one_adapter_v4(ckpt, m, init, mode, tr_it, va_it, cache, dev, x, x["configuration"]["epochs"], sd)
        b9_ds, b11_ds = [], []
        for r in target:
            _, can, v = image_volume(r)
            ih = sha256(r["image_path"])
            boxes, conf, _, _ = predict_locator_v4(loc, v, spec["variant"], spec["threshold"], dev, recover=spec["recover"])
            p9 = np.zeros(v.shape, dtype=bool)
            p11 = np.zeros(v.shape, dtype=bool)
            for z, b in enumerate(boxes):
                if not b:
                    continue
                e = cache.get(r, v, z, ih)
                p9[:, :, z] = baseline_mask(m, e, b, v.shape[:2])
                res = candidate(m, e, b, v.shape[:2], cfg, sd + z, conf[z], box_neighbors(boxes, z))
                p11[:, :, z] = res["candidate"]
            g = label_volume(te_by_pid[r["patient_id"]], can)
            b9_ds.append(dice(p9, g))
            b11_ds.append(dice(p11, g))
        results[str(sd)] = {
            "source_val": val_m,
            "target_B9_dice": float(np.mean(b9_ds)),
            "target_B11_dice": float(np.mean(b11_ds)),
            "target_gain_B11_minus_B9": float(np.mean(np.array(b11_ds) - np.array(b9_ds))),
        }
        print(f"V4 seed_ablation {site} seed={sd} B9={results[str(sd)]['target_B9_dice']:.4f} B11={results[str(sd)]['target_B11_dice']:.4f}", flush=True)
    write_json(out_dir / "summary.json", results)
