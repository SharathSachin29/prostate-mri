#!/usr/bin/env python
"""Consolidate all mandatory SAFE-MedSAM Prostate MRI results into JSON + Markdown tables.

Strictly read-only over all V1/V2/V3/V4/baseline artifacts. Never modifies checkpoints.
Reports Leave-One-Site-Out (LOSO) accurately (no scanner-vendor metadata exists).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.paths import get_paths
from src.v3.integrity import SITES, write_json


def _paired_ci_and_p(a: np.ndarray, b: np.ndarray, seed: int = 42, n_boot: int = 10000) -> Dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ci = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    t_p = float(stats.ttest_1samp(d, 0.0).pvalue) if n > 1 and sd > 1e-12 else 1.0
    try:
        w_p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        w_p = 1.0
    return {
        "n": int(n),
        "mean_diff": float(d.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "ttest_p": t_p,
        "wilcoxon_p": w_p,
    }


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[i]))
        adj[i] = val
        prev = val
    return adj


def main():
    root = get_paths().project_root
    desk = Path("/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM")
    out_dir = root / "runs" / "mandatory"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Desktop V1/V2 B0..B8 (all 6 sites)
    desk_rows = list(csv.DictReader((desk / "results/all_folds/sitewise_b0_b8_summary.csv").open()))
    desk_by_site_m: Dict[str, Dict[str, Dict]] = {}
    for r in desk_rows:
        desk_by_site_m.setdefault(r["site"], {})[r["method"]] = r

    # 2. Load DecoderFT (6 sites)
    dft = {}
    for s in SITES:
        p = root / "runs/v4_baselines/medsam_decoder_ft/desktop_boxes" / s / "summary.json"
        if p.is_file():
            dft[s] = json.loads(p.read_text())

    # 3. Load nnU-Net 2D (6 sites)
    nnu_p = root / "runs/v4_baselines/nnunet_2d/summary.json"
    nnu = json.loads(nnu_p.read_text()) if nnu_p.is_file() else {}

    # 4. Load V4 pilot (HK, BIDMC)
    v4 = {}
    for s in ("HK", "BIDMC"):
        p = root / "runs/v4/v4-001" / s / "evaluation.json"
        if p.is_file():
            v4[s] = json.loads(p.read_text())

    # 5. Load matched 3-seed (seeds 42, 43, 44 from identical runs/mandatory/seeds/ config)
    #    Keep original Desktop seed=42 separately for full transparency.
    seeds_out = {}
    desktop_s42 = {}
    matched_b1_by_seed: Dict[str, Dict[str, float]] = {}
    matched_b4_by_seed: Dict[str, Dict[str, float]] = {}
    for s in SITES:
        desktop_s42[s] = {
            "B1": float(desk_by_site_m[s]["B1"]["mean_3d_dice"]),
            "B4": float(desk_by_site_m[s]["B4"]["mean_3d_dice"]),
        }
        b1s, b4s = {}, {}
        h1s, h4s = {}, {}
        for sd in ("42", "43", "44"):
            sp = root / "runs/mandatory/seeds" / s / f"seed_{sd}" / "summary.json"
            if sp.is_file():
                d = json.loads(sp.read_text())
                b1s[sd] = float(d["B1_dice"])
                b4s[sd] = float(d["B4_dice"])
                h1s[sd] = d.get("B1_hd95_mm")
                h4s[sd] = d.get("B4_hd95_mm")
                for pt in d.get("patients", []):
                    matched_b1_by_seed.setdefault(sd, {})[pt["patient_id"]] = float(pt["B1"]["dice"])
                    matched_b4_by_seed.setdefault(sd, {})[pt["patient_id"]] = float(pt["B4"]["dice"])
        vals_b1 = list(b1s.values())
        vals_b4 = list(b4s.values())
        gains = [b4s[k] - b1s[k] for k in b1s]
        h1v = [v for v in h1s.values() if v is not None]
        h4v = [v for v in h4s.values() if v is not None]
        seeds_out[s] = {
            "B1": b1s, "B4": b4s,
            "B1_mean": float(np.mean(vals_b1)) if vals_b1 else None,
            "B1_std": float(np.std(vals_b1, ddof=1)) if len(vals_b1) > 1 else 0.0,
            "B4_mean": float(np.mean(vals_b4)) if vals_b4 else None,
            "B4_std": float(np.std(vals_b4, ddof=1)) if len(vals_b4) > 1 else 0.0,
            "B1_hd95_mean": float(np.mean(h1v)) if h1v else None,
            "B4_hd95_mean": float(np.mean(h4v)) if h4v else None,
            "gain_mean": float(np.mean(gains)) if gains else None,
            "gain_std": float(np.std(gains, ddof=1)) if len(gains) > 1 else 0.0,
            "desktop_seed42_B1": desktop_s42[s]["B1"],
            "desktop_seed42_B4": desktop_s42[s]["B4"],
        }

    # Paired stats across matched 3-seed patient-averaged B4 - B1 (n=116)
    matched_stats = []
    common_sds = sorted(set(matched_b1_by_seed) & set(matched_b4_by_seed))
    if len(common_sds) == 3:
        pids = sorted(set.intersection(*(set(matched_b1_by_seed[sd]) for sd in common_sds)))
        avg_b1 = np.array([np.mean([matched_b1_by_seed[sd][pid] for sd in common_sds]) for pid in pids])
        avg_b4 = np.array([np.mean([matched_b4_by_seed[sd][pid] for sd in common_sds]) for pid in pids])
        matched_stats.append({"comparison": "matched_3seed_avg_B4_minus_B1", **_paired_ci_and_p(avg_b4, avg_b1)})
        for sd in common_sds:
            a1 = np.array([matched_b1_by_seed[sd][pid] for pid in pids])
            a4 = np.array([matched_b4_by_seed[sd][pid] for pid in pids])
            matched_stats.append({"comparison": f"matched_seed{sd}_B4_minus_B1", **_paired_ci_and_p(a4, a1)})
        ta = _holm([c["ttest_p"] for c in matched_stats])
        wa = _holm([c["wilcoxon_p"] for c in matched_stats])
        for c, t_v, w_v in zip(matched_stats, ta, wa):
            c["ttest_p_holm"] = t_v
            c["wilcoxon_p_holm"] = w_v

    # 5b. Load oracle-box MedSAM zero-shot diagnostic (if present)
    ora_p = root / "runs/mandatory/medsam_oracle_zeroshot.json"
    ora = json.loads(ora_p.read_text()) if ora_p.is_file() else {}

    # 6. Load param ablation (HK, BIDMC)
    param_ab = {}
    for s in ("HK", "BIDMC"):
        p = root / "runs/v4/v4-001" / s / "param_ablation" / "summary.json"
        if p.is_file():
            param_ab[s] = json.loads(p.read_text())

    # 7. Paired stats on Desktop 6-site patient CSV (116 patients)
    pt_csv = desk / "results/all_folds/all_patients_6sites_incl_hk_exploratory.csv"
    paired_stats_out = []
    if pt_csv.is_file():
        pts = list(csv.DictReader(pt_csv.open()))
        by_m: Dict[str, Dict[str, float]] = {}
        for r in pts:
            by_m.setdefault(r["method"], {})[r["patient_id"]] = float(r.get("dice") or r.get("3d_dice") or 0.0)
        for a, b in [("B2", "B1"), ("B3", "B1"), ("B4", "B1"), ("B8", "B1"), ("B8", "B4"), ("B4", "B0"), ("B1", "B0")]:
            if a in by_m and b in by_m:
                pids = sorted(set(by_m[a]) & set(by_m[b]))
                st = _paired_ci_and_p(np.array([by_m[a][pid] for pid in pids]), np.array([by_m[b][pid] for pid in pids]))
                paired_stats_out.append({"comparison": f"{a}_minus_{b}", **st})
        if paired_stats_out:
            t_adj = _holm([c["ttest_p"] for c in paired_stats_out])
            w_adj = _holm([c["wilcoxon_p"] for c in paired_stats_out])
            for c, ta, wa in zip(paired_stats_out, t_adj, w_adj):
                c["ttest_p_holm"] = ta
                c["wilcoxon_p_holm"] = wa

    # 8. Build Markdown table
    lines = ["# Consolidated Mandatory Results — SAFE-MedSAM Prostate MRI (LOSO)\n"]
    lines.append("## Six-Site Comparison Table (Mean 3D Dice / HD95 mm)\n")
    lines.append("| Site | Role | `B0` (Zero-Shot) | `B1` (Adapter) | `B2` (TENT) | `B3` (Cons.) | `B4` (Comb.) | `B8` (V2 Gate) | `B8 AUROC` | `DecoderFT` (~4.06M) | `nnU-Net 2D` (100 ep) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in SITES:
        role = "exploratory" if s == "HK" else "outer_LOSO"
        dm = desk_by_site_m[s]
        b0 = f"{float(dm['B0']['mean_3d_dice']):.4f} / {float(dm['B0']['mean_3d_hd95_mm']):.1f}"
        b1 = f"{float(dm['B1']['mean_3d_dice']):.4f} / {float(dm['B1']['mean_3d_hd95_mm']):.1f}"
        b2 = f"{float(dm['B2']['mean_3d_dice']):.4f} / {float(dm['B2']['mean_3d_hd95_mm']):.1f}"
        b3 = f"{float(dm['B3']['mean_3d_dice']):.4f} / {float(dm['B3']['mean_3d_hd95_mm']):.1f}"
        b4 = f"{float(dm['B4']['mean_3d_dice']):.4f} / {float(dm['B4']['mean_3d_hd95_mm']):.1f}"
        b8 = f"{float(dm['B8']['mean_3d_dice']):.4f} / {float(dm['B8']['mean_3d_hd95_mm']):.1f}"
        au = dm["B8"].get("cand_harm_auroc_005") or "N/A"
        au_s = f"{float(au):.4f}" if au not in ("", "N/A") else "N/A"
        dft_s = f"{dft[s]['mean_3d_dice']:.4f} / {dft[s]['mean_3d_hd95_mm']:.1f}" if s in dft and dft[s].get("mean_3d_hd95_mm") is not None else ("PENDING" if s not in dft else f"{dft[s]['mean_3d_dice']:.4f} / N/A")
        nnu_ps = nnu.get("per_site", {}).get(s)
        nnu_s = f"{nnu_ps['mean_3d_dice']:.4f} / {nnu_ps['mean_3d_hd95_mm']:.1f}" if nnu_ps and nnu_ps.get("mean_3d_hd95_mm") is not None else ("PENDING" if not nnu_ps else f"{nnu_ps['mean_3d_dice']:.4f} / N/A")
        lines.append(f"| {s} | {role} | {b0} | {b1} | {b2} | {b3} | {b4} | {b8} | {au_s} | {dft_s} | {nnu_s} |")

    lines.append("\n## Three-Seed Results — Matched Identical Config (`seeds 42, 43, 44`, 70,208-param Adapter, Desktop Boxes)\n")
    lines.append("*Config: `AdamW(lr=1e-4, weight_decay=0.01)`, `epochs=10`, `patience=4`, `perturb_frac=0.20`, all axial slices, global shuffle, `accum=4`. Original Desktop `seed=42` preserved separately.*\n")
    lines.append("| Site | `B1` Mean ± SD | `B4` Mean ± SD | `B4 - B1` Mean ± SD | Orig. Desktop `s=42` (`B1`/`B4`) | Seeds |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for s in SITES:
        r = seeds_out[s]
        lines.append(f"| {s} | {r['B1_mean']:.4f} ± {r['B1_std']:.4f} | {r['B4_mean']:.4f} ± {r['B4_std']:.4f} | {r['gain_mean']:+.4f} ± {r['gain_std']:.4f} | {r['desktop_seed42_B1']:.4f} / {r['desktop_seed42_B4']:.4f} | {','.join(sorted(r['B1'].keys()))} |")

    if matched_stats:
        lines.append("\n## Paired Statistical Comparisons — Matched 3-Seed (`n=116`, 10,000 Bootstrap)\n")
        lines.append("| Comparison | n | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | t-test p (Holm) |")
        lines.append("|---|---:|---:|---|---:|---:|")
        for c in matched_stats:
            lines.append(f"| `{c['comparison']}` | {c['n']} | {c['mean_diff']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['wilcoxon_p_holm']:.4g} | {c['ttest_p_holm']:.4g} |")

    if ora:
        lines.append("\n## Diagnostic Only: Oracle-Box MedSAM Zero-Shot Upper Bound (NOT Label-Free)\n")
        lines.append(f"*Ground-truth tight boxes (`padding_px=4`), zero training. 6-site macro Dice = **`{ora['site_macro_dice']:.4f}`**, 116-pt weighted Dice = **`{ora['patient_weighted_dice']:.4f}`**, weighted HD95 = **`{ora['patient_weighted_hd95_mm']:.2f} mm`**.*\n")
        lines.append("| Site | n | Mean 3D Dice ± SD | IoU | Prec | Rec | HD95 (mm) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for s in SITES:
            ps = ora["per_site"][s]
            lines.append(f"| {s} | {ps['n_patients']} | {ps['mean_3d_dice']:.4f} ± {ps['std_3d_dice']:.4f} | {ps['mean_3d_iou']:.4f} | {ps['mean_3d_precision']:.4f} | {ps['mean_3d_recall']:.4f} | {ps['mean_3d_hd95_mm']:.2f} |")

    if param_ab:
        lines.append("\n## Adapted-Parameter Ablation (Bottleneck Dim)\n")
        lines.append("| Site | Dim | Adapter Params | Target Dice | Target HD95 (mm) |")
        lines.append("|---|---:|---:|---:|---:|")
        for s, d in param_ab.items():
            if s in v4:
                pm = v4[s]["summary"]["B9"]["patient_macro"]
                hds = [pt["methods"]["B9"]["hd95"] for pt in v4[s]["patients"] if pt["methods"]["B9"].get("hd95") is not None]
                lines.append(f"| {s} | 64 (reused) | 70,208 | {pm['dice']:.4f} | {np.mean(hds):.2f} |")
            for dim, v in sorted(d.items(), key=lambda x: int(x[0])):
                hd = f"{v['target_hd95']:.2f}" if v.get("target_hd95") is not None else "N/A"
                lines.append(f"| {s} | {dim} | {v['params']['adapter_params']:,} | {v['target_dice']:.4f} | {hd} |")

    if paired_stats_out:
        lines.append("\n## Paired Statistical Comparisons (Desktop 116 Patients, 10,000 Bootstrap)\n")
        lines.append("| Comparison | n | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | t-test p (Holm) |")
        lines.append("|---|---:|---:|---|---:|---:|")
        for c in paired_stats_out:
            lines.append(f"| `{c['comparison']}` | {c['n']} | {c['mean_diff']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['wilcoxon_p_holm']:.4g} | {c['ttest_p_holm']:.4g} |")

    # Save JSON + MD
    payload = {
        "protocol": "LOSO (no scanner-vendor metadata available)",
        "decoder_ft_sites": sorted(dft.keys()),
        "nnunet_sites": sorted(nnu.get("per_site", {}).keys()),
        "seeds": seeds_out,
        "matched_3seed_stats": matched_stats,
        "oracle_zeroshot_diagnostic": {k: ora.get(k) for k in ("site_macro_dice", "patient_weighted_dice", "patient_weighted_hd95_mm")} if ora else None,
        "param_ablation": param_ab,
        "paired_stats_desktop_116": paired_stats_out,
        "decoder_ft": {s: {"dice": d["mean_3d_dice"], "hd95": d["mean_3d_hd95_mm"], "trainable_params": d["trainable_params"]} for s, d in dft.items()},
        "nnunet_2d_100ep": {s: {"dice": d["mean_3d_dice"], "hd95": d["mean_3d_hd95_mm"]} for s, d in nnu.get("per_site", {}).items()},
    }
    write_json(out_dir / "consolidated_results.json", payload)
    (out_dir / "consolidated_results.md").write_text("\n".join(lines) + "\n")
    print("Wrote", out_dir / "consolidated_results.md")


if __name__ == "__main__":
    main()
