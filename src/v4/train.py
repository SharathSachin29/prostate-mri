"""V4 training: 25-ep L0/L1/L2, recall-aware L3 selection, site-OOF prompts, robust adapter selection."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from skimage.transform import resize
from torch.nn import functional as F

from src.preprocessing.nifti_utils import compute_oracle_box_from_mask, normalize_mri_slice, perturb_bounding_box
from src.v3.data import dice, image_volume, label_volume, metrics
from src.v3.geometry import adjacent_indices, box_iou
from src.v3.integrity import seal, sha256, verify_artifact, write_json
from src.v3.locator import VARIANTS, augment, extract_box, make_locator
from src.v3.tta import baseline_mask
from src.v4.adapter_cfg import build_site_oof_splits, sample_prompt_v4, select_adapter_v4
from src.v4.locator_cfg import (
    LOCATOR_BATCH_SIZE_V4,
    LOCATOR_MAX_EPOCHS_V4,
    LOCATOR_MIN_SOURCE_RECALL,
    LOCATOR_PATIENCE_V4,
    LOCATOR_THRESHOLDS_V4,
    recover_boxes_v4,
    select_locator_v4,
)


def loss_fn(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = logit.sigmoid()
    return F.binary_cross_entropy_with_logits(logit, y) + 1.0 - (2.0 * (p * y).sum() + 1.0) / (p.sum() + y.sum() + 1.0)


def save_weights(path: Path, state, identity: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + path.name)
    torch.save(state, tmp)
    os.replace(tmp, path)
    seal(path, identity)


def load_weights(path: Path, identity: dict, device: torch.device):
    verify_artifact(path, identity)
    return torch.load(path, map_location=device, weights_only=True)


@torch.no_grad()
def _predict_locator_probs(model, vol: np.ndarray, variant: str, device: torch.device, batch: int = 8) -> List[np.ndarray]:
    model.eval()
    n = vol.shape[2]
    size, channels = VARIANTS[variant]
    slices = np.stack([
        resize(normalize_mri_slice(vol[:, :, z], as_uint8=False), (size, size), order=1,
               preserve_range=True, anti_aliasing=True).astype(np.float32)
        for z in range(n)
    ])
    ps: List[np.ndarray] = []
    for off in range(0, n, batch):
        end = min(n, off + batch)
        bx = np.stack([
            np.stack([slices[i] for i in ((z,) if channels == 1 else adjacent_indices(z, n))])
            for z in range(off, end)
        ])
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            p = model(torch.from_numpy(bx).to(device)).sigmoid().float().cpu().numpy()[:, 0]
        ps.extend(p)
    return ps


def _boxes_from_probs(ps: List[np.ndarray], hw: Tuple[int, int], size: int, threshold: float, recover: bool = False):
    min_area = max(20, round(20 * (size / 128) ** 2))
    boxes = [extract_box(p, hw, threshold, min_area) for p in ps]
    conf = [float(np.quantile(p, 0.98)) for p in ps]
    weak = [extract_box(p, hw, max(0.10, threshold - 0.10), max(8, min_area // 2)) for p in ps]
    status = ["detected" if b is not None else "absent_or_unreliable" for b in boxes]
    if recover:
        boxes, status = recover_boxes_v4(boxes, conf, weak, min_conf=max(0.12, threshold - 0.10))
    return boxes, conf, status


@torch.no_grad()
def predict_locator_v4(model, vol: np.ndarray, variant: str, threshold: float, device: torch.device, recover: bool = False, batch: int = 8):
    """V4 locator inference supporting both 1- and 2-slice conservative L3 recovery."""
    hw = vol.shape[:2]
    size, _ = VARIANTS[variant]
    ps = _predict_locator_probs(model, vol, variant, device, batch=batch)
    boxes, conf, status = _boxes_from_probs(ps, hw, size, threshold, recover=recover)
    masks = np.stack([
        resize((p > threshold).astype(np.uint8), hw, order=0, preserve_range=True, anti_aliasing=False) > 0
        for p in ps
    ], axis=2)
    return boxes, conf, status, masks


def _preload_locator_vols(records, size: int):
    items = []
    for r in records:
        _, can, v = image_volume(r)
        g = label_volume(r, can)
        xs = np.stack([
            resize(normalize_mri_slice(v[:, :, z], as_uint8=False), (size, size), order=1,
                   preserve_range=True, anti_aliasing=True).astype(np.float32)
            for z in range(v.shape[2])
        ])
        ys = np.stack([
            resize(g[:, :, z].astype(np.float32), (size, size), order=0,
                   preserve_range=True, anti_aliasing=False).astype(np.float32)
            for z in range(v.shape[2])
        ])
        items.append((r, can, v, g, xs, ys))
    return items


def _fit_one_locator(variant: str, tr_items, va_items, device: torch.device, epochs: int, seed: int, patience: int = LOCATOR_PATIENCE_V4, batch_size: int = LOCATOR_BATCH_SIZE_V4, log_prefix: str = "locator"):
    size, channels = VARIANTS[variant]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_locator(variant).to(device)
    tr_index = [(vi, z) for vi, it in enumerate(tr_items) for z in range(it[4].shape[0])]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    best = -1.0
    stale = 0
    best_state = None
    best_ep = 0
    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(len(tr_index))
        for start in range(0, len(perm), batch_size):
            xs, ys = [], []
            for pi in perm[start:start + batch_size]:
                vi, z = tr_index[int(pi)]
                vxs, vys = tr_items[vi][4], tr_items[vi][5]
                ids = (z,) if channels == 1 else adjacent_indices(z, vxs.shape[0])
                x = np.stack([vxs[i] for i in ids])
                y = vys[z]
                if variant != "L0":
                    x, y = augment(x, y, rng)
                xs.append(x)
                ys.append(y)
            xb = torch.from_numpy(np.stack(xs)).to(device)
            yb = torch.from_numpy(np.stack(ys)[:, None]).float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                loss = loss_fn(model(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite locator loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        model.eval()
        ds = []
        with torch.no_grad():
            for _, _, _, _, vxs, vys in va_items:
                n = vxs.shape[0]
                preds = []
                for off in range(0, n, batch_size):
                    bx = np.stack([
                        np.stack([vxs[i] for i in ((z,) if channels == 1 else adjacent_indices(z, n))])
                        for z in range(off, min(n, off + batch_size))
                    ])
                    with torch.autocast(device_type="cuda"):
                        pr = (model(torch.from_numpy(bx).to(device)).sigmoid()[:, 0] > 0.35).cpu().numpy()
                    preds.append(pr)
                ds.append(dice(np.concatenate(preds, axis=0), vys > 0))
        m = float(np.mean(ds))
        if (ep + 1) in (1, 5, 10, 15, 20, epochs) or m > best:
            print(f"  {log_prefix} {variant} ep={ep+1}/{epochs} val_dice@0.35={m:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if m > best:
            best = m
            best_ep = ep + 1
            stale = 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return model, best_state, {"best_val_dice": best, "best_epoch": best_ep}


def _loc_stats_from_probs(cached_probs, val_vols, variant: str, threshold: float, recover: bool, mask_metrics_cache: dict):
    t = time.perf_counter()
    size, _ = VARIANTS[variant]
    rows = []
    for (r, can, v, g), ps in zip(val_vols, cached_probs):
        hw = v.shape[:2]
        boxes, _, _ = _boxes_from_probs(ps, hw, size, threshold, recover=recover)
        mkey = (r["patient_id"], float(threshold))
        if mkey not in mask_metrics_cache:
            m = np.stack([
                resize((p > threshold).astype(np.uint8), hw, order=0, preserve_range=True, anti_aliasing=False) > 0
                for p in ps
            ], axis=2)
            mask_metrics_cache[mkey] = metrics(m, g, can.header.get_zooms()[:3])
        fg = hit = false = 0
        ious, cover, fp_area = [], [], []
        for z, b in enumerate(boxes):
            a = g[:, :, z]
            gt = compute_oracle_box_from_mask(a)
            fg += int(gt is not None)
            hit += int(gt is not None and b is not None)
            false += int(gt is None and b is not None)
            if gt is not None:
                ious.append(box_iou(gt, b))
                cover.append(float(a[b[1]:b[3], b[0]:b[2]].sum() / a.sum()) if b else 0.0)
            elif b:
                fp_area.append((b[2] - b[0]) * (b[3] - b[1]) / a.size)
        rows.append({
            "patient_id": r["patient_id"], "fg": fg, "hit": hit, "false": false,
            "box_iou": float(np.mean(ious)) if ious else 0.0,
            "coverage": float(np.mean(cover)) if cover else 0.0,
            "fp_region_fraction": float(np.mean(fp_area)) if fp_area else 0.0,
            **mask_metrics_cache[mkey],
        })
    recall = sum(r["hit"] for r in rows) / max(1, sum(r["fg"] for r in rows))
    precision = sum(r["hit"] for r in rows) / max(1, sum(r["hit"] + r["false"] for r in rows))
    mean_cov = float(np.mean([r["coverage"] for r in rows]))
    mean_biou = float(np.mean([r["box_iou"] for r in rows]))
    return {
        "variant": variant, "threshold": float(threshold), "recover": bool(recover),
        "foreground_recall": float(recall), "foreground_precision": float(precision),
        "miss_rate": float(1.0 - recall), "mean_coverage": mean_cov, "mean_box_iou": mean_biou,
        "patient_dice": float(np.mean([r["dice"] for r in rows])),
        "seconds": time.perf_counter() - t,
        "patients": rows,
    }


def _loc_stats_preloaded(model, val_vols, variant: str, threshold: float, recover: bool, device: torch.device):
    cached_probs = [_predict_locator_probs(model, v, variant, device) for _, _, v, _ in val_vols]
    return _loc_stats_from_probs(cached_probs, val_vols, variant, threshold, recover, {})


def train_locators_v4(root: Path, train, val, device: torch.device, identity: dict, seed: int, max_epochs: int = LOCATOR_MAX_EPOCHS_V4):
    val_vols = []
    for r in val:
        _, can, v = image_volume(r)
        val_vols.append((r, can, v, label_volume(r, can)))
    reports = []
    models = {}
    train_meta = {}
    for variant in VARIANTS:
        size, _ = VARIANTS[variant]
        p = root / f"locator_{variant}.pth"
        ident = {
            **identity, "kind": "locator_v4", "variant": variant,
            "epochs": max_epochs, "patience": LOCATOR_PATIENCE_V4,
            "batch": LOCATOR_BATCH_SIZE_V4, "lr": 1e-3, "weight_decay": 1e-4, "cosine": True,
        }
        if p.exists():
            m = make_locator(variant).to(device)
            m.load_state_dict(load_weights(p, ident, device))
            models[variant] = m
            train_meta[variant] = {"reused": True}
        else:
            tr_it = _preload_locator_vols(train, size)
            va_it = _preload_locator_vols(val, size)
            m, st, info = _fit_one_locator(variant, tr_it, va_it, device, max_epochs, seed, log_prefix="V4-loc")
            save_weights(p, st, ident)
            models[variant] = m
            train_meta[variant] = info
            del tr_it, va_it
        # Actually compute probabilities once per variant and reuse mask metrics across recover={False,True}.
        cached_probs = [_predict_locator_probs(models[variant], v, variant, device) for _, _, v, _ in val_vols]
        mask_metrics_cache = {}
        t_sw = time.perf_counter()
        for th in LOCATOR_THRESHOLDS_V4:
            for rec in ((False,) if variant == "L0" else (False, True)):
                reports.append(_loc_stats_from_probs(cached_probs, val_vols, variant, th, rec, mask_metrics_cache))
        print(f"  V4-loc {variant} threshold sweep done ({time.perf_counter()-t_sw:.1f}s)", flush=True)
        del cached_probs, mask_metrics_cache
    sel = select_locator_v4(reports, min_recall=LOCATOR_MIN_SOURCE_RECALL)
    sel["training_meta"] = train_meta
    write_json(root / "locator_selection.json", sel)
    return models, sel


def build_oof_train_boxes(root: Path, train, spec: dict, device: torch.device, identity: dict, seed: int, epochs: int = 16):
    """Train leave-one-source-site-out sub-locators inside source_train for leak-free OOF boxes."""
    out_p = root / "oof_train_boxes.json"
    if out_p.exists():
        from src.v3.integrity import read_json
        return read_json(out_p)
    variant = spec["variant"]
    size, _ = VARIANTS[variant]
    all_items = _preload_locator_vols(train, size)
    by_pid = {it[0]["patient_id"]: it for it in all_items}
    folds = build_site_oof_splits(train)
    oof_boxes: Dict[str, List[Optional[List[int]]]] = {}
    for held_s, tr_recs, va_recs in folds:
        tr_it = [by_pid[r["patient_id"]] for r in tr_recs]
        va_it = [by_pid[r["patient_id"]] for r in va_recs]
        sub_p = root / f"oof_locator_{variant}_excl_{held_s}.pth"
        sub_ident = {**identity, "kind": "oof_sublocator_v4", "variant": variant, "excluded_source_site": held_s, "epochs": epochs}
        if sub_p.exists():
            m = make_locator(variant).to(device)
            m.load_state_dict(load_weights(sub_p, sub_ident, device))
        else:
            m, st, _ = _fit_one_locator(variant, tr_it, va_it, device, epochs, seed, patience=5, log_prefix=f"OOF({held_s})")
            save_weights(sub_p, st, sub_ident)
        for it in va_it:
            boxes, _, _, _ = predict_locator_v4(m, it[2], variant, spec["threshold"], device, recover=spec["recover"])
            oof_boxes[it[0]["patient_id"]] = [list(b) if b is not None else None for b in boxes]
    del all_items, by_pid
    write_json(out_p, oof_boxes)
    return oof_boxes


def _preload_adapter_vols_v4(records, loc, spec: dict, device: torch.device, oof_boxes: Optional[dict] = None, shift_seed: int = 1234):
    rng = np.random.default_rng(shift_seed)
    items = []
    for r in records:
        _, can, v = image_volume(r)
        g = label_volume(r, can)
        hw = v.shape[:2]
        ih = sha256(r["image_path"])
        clean_boxes = predict_locator_v4(loc, v, spec["variant"], spec["threshold"], device, recover=spec["recover"])[0]
        shifted_boxes = [
            perturb_bounding_box(b, hw, 0.15, 0.15, rng) if b is not None else None
            for b in clean_boxes
        ]
        ob = None
        if oof_boxes is not None and r["patient_id"] in oof_boxes:
            ob = [tuple(b) if b is not None else None for b in oof_boxes[r["patient_id"]]]
        items.append({
            "r": r, "v": v, "g": g, "hw": hw, "ih": ih,
            "clean_boxes": clean_boxes, "shifted_boxes": shifted_boxes, "oof_boxes": ob,
        })
    return items


@torch.no_grad()
def _adapter_val_v4(model, va_items, cache):
    ds_c, fg_c, ds_s = [], [], []
    for it in va_items:
        g = it["g"]
        mc = np.zeros_like(g)
        ms = np.zeros_like(g)
        for z, (bc, bs) in enumerate(zip(it["clean_boxes"], it["shifted_boxes"])):
            if bc is not None or bs is not None:
                emb = cache.get(it["r"], it["v"], z, it["ih"])
                if bc is not None:
                    mc[:, :, z] = baseline_mask(model, emb, bc, it["hw"])
                if bs is not None:
                    ms[:, :, z] = baseline_mask(model, emb, bs, it["hw"])
            if g[:, :, z].any():
                fg_c.append(dice(mc[:, :, z], g[:, :, z]))
        ds_c.append(dice(mc, g))
        ds_s.append(dice(ms, g))
    return {
        "patient_dice_clean": float(np.mean(ds_c)),
        "patient_dice_shifted": float(np.mean(ds_s)),
        "foreground_slice_dice_clean": float(np.mean(fg_c)) if fg_c else None,
    }


def train_one_adapter_v4(
    out_path: Path,
    model,
    initial_state,
    mode: str,
    tr_items,
    va_items,
    cache,
    device: torch.device,
    identity: dict,
    epochs: int,
    seed: int,
    bottleneck_dim: int = 64,
    lr: float = 1e-4,
    patience: int = 5,
):
    from src.v3.tta import as_box

    ident = {
        **identity, "kind": "adapter_v4", "mode": mode, "epochs": epochs,
        "lr": lr, "accum": 4, "bottleneck_dim": bottleneck_dim, "global_shuffle": True, "seed": seed,
    }
    model.adapter.load_state_dict(initial_state)
    if out_path.exists():
        model.adapter.load_state_dict(load_weights(out_path, ident, device))
        return _adapter_val_v4(model, va_items, cache)

    rng = np.random.default_rng(seed)
    tr_index = [(vi, z) for vi, it in enumerate(tr_items) for z in range(it["v"].shape[2])]
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda")
    best_score = -1.0
    stale = 0
    best_state = None
    best_metrics = None
    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        n = 0
        for pi in rng.permutation(len(tr_index)):
            vi, z = tr_index[int(pi)]
            it = tr_items[vi]
            gt = it["g"][:, :, z]
            hw = it["hw"]
            h, w = hw
            oracle = compute_oracle_box_from_mask(gt, padding_px=4)
            if oracle is None:
                oracle = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
            ob = it["oof_boxes"][z] if it["oof_boxes"] is not None else None
            b = sample_prompt_v4(mode, oracle, ob, hw, rng, perturb_bounding_box)
            emb = cache.get(it["r"], it["v"], z, it["ih"])
            y = torch.from_numpy(gt[None, None]).float().to(device)
            with torch.autocast(device_type="cuda"):
                loss = loss_fn(model.forward_from_embeddings(emb, as_box(b, hw, device), hw)["logits"], y) / 4.0
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite V4 adapter loss")
            scaler.scale(loss).backward()
            n += 1
            if n % 4 == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        if n % 4:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        st = _adapter_val_v4(model, va_items, cache)
        rob = 0.5 * st["patient_dice_clean"] + 0.5 * st["patient_dice_shifted"]
        print(f"  V4-adapter[{mode} d={bottleneck_dim} s={seed}] ep={ep+1}/{epochs} clean={st['patient_dice_clean']:.4f} shift={st['patient_dice_shifted']:.4f} rob={rob:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if rob > best_score:
            best_score = rob
            stale = 0
            best_state = model.snapshot_adapter_state()
            best_metrics = st
        else:
            stale += 1
        if stale >= patience:
            break
    save_weights(out_path, best_state, ident)
    model.restore_adapter_state(best_state)
    return best_metrics


def train_adapters_v4(root: Path, model, cache, train, val, device: torch.device, identity: dict, epochs: int, seed: int, locators, selection: dict, modes: Tuple[str, ...] = ("oracle_perturbed", "noisy", "predicted_oof", "mix_robust")):
    spec = selection["selected"]
    loc = locators[spec["variant"]]
    oof_boxes = build_oof_train_boxes(root, train, spec, device, identity, seed) if any(m in ("predicted_oof", "mix_robust") for m in modes) else None
    tr_items = _preload_adapter_vols_v4(train, loc, spec, device, oof_boxes=oof_boxes)
    va_items = _preload_adapter_vols_v4(val, loc, spec, device, oof_boxes=None)
    torch.manual_seed(seed)
    initial = {k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()}
    reports = {}
    for mode in modes:
        out_p = root / f"adapter_{mode}.pth"
        reports[mode] = train_one_adapter_v4(
            out_p, model, initial, mode, tr_items, va_items, cache, device, identity, epochs, seed
        )
    sel = select_adapter_v4(reports)
    write_json(root / "adapter_selection.json", sel)
    return sel
