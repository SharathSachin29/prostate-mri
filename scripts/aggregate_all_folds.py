"""Aggregate all 5 outer LOVO folds (BIDMC, BMC, I2CVB, RUNMC, UCL) + separated HK exploratory.

Produces:
- results/all_folds/all_patients_5folds_b0_b8.csv (n=104 patients)
- results/all_folds/all_patients_6sites_incl_hk_exploratory.csv (n=116 patients)
- results/all_folds/sitewise_b0_b8_summary.csv
- results/all_folds/macro_and_weighted_summary.csv
- results/all_folds/aggregate_statistics.json
- results/figures/all_folds_*.png (5 publication-quality figures)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.evaluation.metrics_v2 import (
    compute_binary_auroc_auprc,
    patient_paired_bootstrap_ci,
)

OUTER_SITES = ["BIDMC", "BMC", "I2CVB", "RUNMC", "UCL"]
METHODS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]
HARM_THRESHOLD = 0.005


def _load_hk_exploratory_rows(paths: Any) -> List[Dict[str, Any]]:
    """Merge preserved V1 HK (B0-B5) and V2 exploratory HK (B6-B8) without modifying either."""
    lf_csv = paths.metrics_dir / "prostate_HK_label_free" / "per_patient_3d_results.csv"
    v2_csv = paths.metrics_dir / "prostate_HK_v2_exploratory" / "per_patient_3d_v2.csv"
    by_mp: Dict[tuple[str, str], Dict[str, Any]] = {}
    with lf_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("B0", "B1", "B2", "B3", "B4", "B5"):
                by_mp[(r["method"], r["patient_id"])] = {
                    "site": "HK",
                    "split_role": "exploratory",
                    "method": r["method"],
                    "patient_id": r["patient_id"],
                    "dice": float(r["dice"]),
                    "iou": float(r["iou"]),
                    "hd95": float(r["hd95"]) if r["hd95"] else float("nan"),
                }
    if v2_csv.is_file():
        with v2_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["method"] in ("B6", "B7", "B8"):
                    by_mp[(r["method"], r["patient_id"])] = {
                        "site": "HK",
                        "split_role": "exploratory",
                        "method": r["method"],
                        "patient_id": r["patient_id"],
                        "dice": float(r["dice"]),
                        "iou": float(r["iou"]),
                        "hd95": float(r["hd95"]) if r["hd95"] else float("nan"),
                    }
    return list(by_mp.values())


def _save_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    paths = get_paths()
    out_dir = paths.results_dir / "all_folds"
    fig_dir = paths.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fold_summaries: Dict[str, Dict[str, Any]] = {}
    outer_pat_rows: List[Dict[str, Any]] = []
    outer_slice_rows: List[Dict[str, Any]] = []
    site_rows: List[Dict[str, Any]] = []

    for site in OUTER_SITES:
        fdir = paths.results_dir / "outer_folds" / f"fold_{site}"
        s_json = fdir / "fold_summary.json"
        if not s_json.is_file():
            raise FileNotFoundError(f"Missing completed fold summary for {site}: {s_json}")
        data = json.loads(s_json.read_text(encoding="utf-8"))
        fold_summaries[site] = data

        with (fdir / "per_patient_3d_b0_b8.csv").open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                outer_pat_rows.append({
                    "site": r["site"],
                    "split_role": "outer_lovo",
                    "method": r["method"],
                    "patient_id": r["patient_id"],
                    "dice": float(r["dice"]),
                    "iou": float(r["iou"]),
                    "hd95": float(r["hd95"]) if r["hd95"] else float("nan"),
                })

        sl_csv = fdir / "per_slice_decisions.csv"
        if sl_csv.is_file():
            with sl_csv.open("r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    outer_slice_rows.append(r)

        ev = data["evaluation"]
        for m in METHODS:
            md = ev["methods"][m]
            ge = md.get("gate_eval") or {}
            det = ge.get("candidate_harm_detection_lt_thr") or {}
            site_rows.append({
                "site": site,
                "split_role": "outer_lovo",
                "n_patients": ev["n_test_patients"],
                "n_eval_slices": ev["n_eval_slices"],
                "method": m,
                "mean_3d_dice": md["mean_3d_dice"],
                "std_3d_dice": md["std_3d_dice"],
                "mean_3d_iou": md["mean_3d_iou"],
                "mean_3d_hd95_mm": md["mean_3d_hd95_mm"],
                "gain_vs_B1": (md["paired_vs_B1"] or {}).get("mean_diff", 0.0),
                "patient_nt_lt_0": md["patient_neg_transfer_lt_0"],
                "patient_nt_lt_005": md["patient_neg_transfer_lt_thr"],
                "rollback_micro": ge.get("rollback_rate_micro", 0.0),
                "rollback_macro": ge.get("rollback_rate_macro_patient", 0.0),
                "harm_accept_mat": ge.get("false_accept_harm_rate_mat"),
                "ben_reject_mat": ge.get("false_reject_beneficial_rate_mat"),
                "cand_harm_auroc_005": det.get("auroc"),
                "cand_harm_auprc_005": det.get("auprc"),
                "peak_vram_mb": ev["peak_gpu_vram_mb"],
            })

    # Append HK exploratory rows separately
    hk_rows = _load_hk_exploratory_rows(paths)
    hk_v1_sum = json.loads((paths.metrics_dir / "prostate_HK_label_free" / "method_comparison_summary.json").read_text(encoding="utf-8"))
    hk_v2_sum = json.loads((paths.metrics_dir / "prostate_HK_v2_exploratory" / "v2_exploratory_summary.json").read_text(encoding="utf-8"))
    hk_v1_map = {r["method"]: r for r in hk_v1_sum["summary"]}
    for m in METHODS:
        if m in ("B0", "B1", "B2", "B3", "B4", "B5"):
            r = hk_v1_map[m]
            site_rows.append({
                "site": "HK", "split_role": "exploratory", "n_patients": 12, "n_eval_slices": 162,
                "method": m, "mean_3d_dice": r["mean_3d_dice"], "std_3d_dice": r["std_3d_dice"],
                "mean_3d_iou": r["mean_3d_iou"], "mean_3d_hd95_mm": r["mean_3d_hd95_mm"],
                "gain_vs_B1": r["mean_adaptation_gain_vs_ref"],
                "patient_nt_lt_0": r["negative_transfer_rate"],
                "patient_nt_lt_005": None,
                "rollback_micro": None if m == "B5" else 0.0,
                "rollback_macro": r["rollback_rate"],
                "harm_accept_mat": None, "ben_reject_mat": None,
                "cand_harm_auroc_005": r["failure_detection_auroc"],
                "cand_harm_auprc_005": None,
                "peak_vram_mb": r["peak_gpu_vram_mb"],
            })
        else:
            md = hk_v2_sum["methods"][m]
            ge = md.get("gate_eval") or {}
            det = ge.get("candidate_harm_detection_lt_thr") or {}
            site_rows.append({
                "site": "HK", "split_role": "exploratory", "n_patients": 12, "n_eval_slices": 162,
                "method": m, "mean_3d_dice": md["mean_3d_dice"], "std_3d_dice": md["std_3d_dice"],
                "mean_3d_iou": md["mean_3d_iou"], "mean_3d_hd95_mm": md["mean_3d_hd95_mm"],
                "gain_vs_B1": (md["paired_vs_B1"] or {}).get("mean_diff", 0.0),
                "patient_nt_lt_0": md["patient_neg_transfer_lt_0"],
                "patient_nt_lt_005": md["patient_neg_transfer_lt_thr"],
                "rollback_micro": ge.get("rollback_rate_micro", 0.0),
                "rollback_macro": ge.get("rollback_rate_macro_patient", 0.0),
                "harm_accept_mat": ge.get("false_accept_harm_rate_mat"),
                "ben_reject_mat": ge.get("false_reject_beneficial_rate_mat"),
                "cand_harm_auroc_005": det.get("auroc"),
                "cand_harm_auprc_005": det.get("auprc"),
                "peak_vram_mb": hk_v2_sum["peak_gpu_vram_mb"],
            })

    _save_csv(outer_pat_rows, out_dir / "all_patients_5folds_b0_b8.csv")
    _save_csv(outer_pat_rows + hk_rows, out_dir / "all_patients_6sites_incl_hk_exploratory.csv")
    _save_csv(site_rows, out_dir / "sitewise_b0_b8_summary.csv")

    # Map patient dice by (method, patient_id) for the 5 outer folds (n=104)
    p_dice_5: Dict[str, Dict[str, float]] = defaultdict(dict)
    p_iou_5: Dict[str, Dict[str, float]] = defaultdict(dict)
    p_hd_5: Dict[str, Dict[str, float]] = defaultdict(dict)
    for r in outer_pat_rows:
        p_dice_5[r["method"]][r["patient_id"]] = r["dice"]
        p_iou_5[r["method"]][r["patient_id"]] = r["iou"]
        p_hd_5[r["method"]][r["patient_id"]] = r["hd95"]
    pids_5 = sorted(p_dice_5["B1"].keys())

    # Macro (equal weight 1/5 per site) & Patient-weighted (n=104) summaries
    macro_weighted_rows: List[Dict[str, Any]] = []
    for m in METHODS:
        s_dices = [fold_summaries[s]["evaluation"]["methods"][m]["mean_3d_dice"] for s in OUTER_SITES]
        s_ious = [fold_summaries[s]["evaluation"]["methods"][m]["mean_3d_iou"] for s in OUTER_SITES]
        s_hd95 = [fold_summaries[s]["evaluation"]["methods"][m]["mean_3d_hd95_mm"] for s in OUTER_SITES if fold_summaries[s]["evaluation"]["methods"][m]["mean_3d_hd95_mm"] is not None]
        s_rb = [((fold_summaries[s]["evaluation"]["methods"][m].get("gate_eval") or {}).get("rollback_rate_micro", 0.0)) for s in OUTER_SITES]
        s_nt0 = [fold_summaries[s]["evaluation"]["methods"][m]["patient_neg_transfer_lt_0"] for s in OUTER_SITES]
        s_nt005 = [fold_summaries[s]["evaluation"]["methods"][m]["patient_neg_transfer_lt_thr"] for s in OUTER_SITES]

        pw_dices = [p_dice_5[m][p] for p in pids_5]
        pw_ious = [p_iou_5[m][p] for p in pids_5]
        pw_hds = [p_hd_5[m][p] for p in pids_5 if np.isfinite(p_hd_5[m][p])]
        diffs_b1 = [p_dice_5[m][p] - p_dice_5["B1"][p] for p in pids_5]

        worst_idx = int(np.argmin(s_dices))
        macro_weighted_rows.append({
            "method": m,
            "n_sites_outer": 5,
            "n_patients_outer": len(pids_5),
            "site_macro_dice": round(float(np.mean(s_dices)), 4),
            "site_macro_iou": round(float(np.mean(s_ious)), 4),
            "site_macro_hd95_mm": round(float(np.mean(s_hd95)), 3) if s_hd95 else None,
            "patient_weighted_dice": round(float(np.mean(pw_dices)), 4),
            "patient_weighted_std": round(float(np.std(pw_dices, ddof=1)), 4),
            "patient_weighted_iou": round(float(np.mean(pw_ious)), 4),
            "patient_weighted_hd95_mm": round(float(np.mean(pw_hds)), 3) if pw_hds else None,
            "mean_gain_vs_B1": round(float(np.mean(diffs_b1)), 5),
            "site_macro_nt_lt_0": round(float(np.mean(s_nt0)), 4),
            "patient_nt_lt_0": round(float(np.mean([d < 0.0 for d in diffs_b1])), 4),
            "patient_nt_lt_005": round(float(np.mean([d < -HARM_THRESHOLD for d in diffs_b1])), 4),
            "site_macro_rollback_micro": round(float(np.mean(s_rb)), 4),
            "worst_site": OUTER_SITES[worst_idx],
            "worst_site_dice": round(float(s_dices[worst_idx]), 4),
        })
    _save_csv(macro_weighted_rows, out_dir / "macro_and_weighted_summary.csv")

    # Predefined primary (B8 vs B4) and secondary paired comparisons on n=104 outer patients
    paired_5: Dict[str, Any] = {}
    for a_m, b_m in [
        ("B8", "B4"), ("B8", "B0"), ("B8", "B1"), ("B8", "B2"),
        ("B8", "B3"), ("B8", "B5"), ("B8", "B6"), ("B8", "B7"),
        ("B4", "B1"), ("B2", "B1"), ("B1", "B0"),
    ]:
        diffs = [p_dice_5[a_m][p] - p_dice_5[b_m][p] for p in pids_5]
        # Site-macro paired difference
        s_diffs = [
            fold_summaries[s]["evaluation"]["methods"][a_m]["mean_3d_dice"]
            - fold_summaries[s]["evaluation"]["methods"][b_m]["mean_3d_dice"]
            for s in OUTER_SITES
        ]
        res = patient_paired_bootstrap_ci(diffs, n_boot=10000, seed=42)
        res["site_macro_diff"] = round(float(np.mean(s_diffs)), 5)
        res["sites_improved"] = int(sum(d > 0 for d in s_diffs))
        res["sites_harmed"] = int(sum(d < 0 for d in s_diffs))
        res["sites_tied"] = int(sum(d == 0 for d in s_diffs))
        res["per_site_diff"] = {s: round(float(d), 5) for s, d in zip(OUTER_SITES, s_diffs)}
        paired_5[f"{a_m}_minus_{b_m}"] = res

    # Pooled slice-level candidate harm AUROC/AUPRC & risk-coverage curve (across 5 outer folds)
    pooled_risk_b8 = [float(r["b8_risk"]) for r in outer_slice_rows]
    pooled_risk_v1 = [float(r["v1_risk"]) for r in outer_slice_rows]
    pooled_ent_d = [float(r["entropy_delta"]) for r in outer_slice_rows]
    pooled_y_mat = [1 if float(r["cand_gain"]) < -HARM_THRESHOLD else 0 for r in outer_slice_rows]
    pooled_y_any = [1 if float(r["cand_gain"]) < 0.0 else 0 for r in outer_slice_rows]
    pooled_gains = np.array([float(r["cand_gain"]) for r in outer_slice_rows], dtype=np.float64)

    pooled_det = {
        "B8_drift_lt_005": compute_binary_auroc_auprc(pooled_risk_b8, pooled_y_mat),
        "B8_drift_lt_0": compute_binary_auroc_auprc(pooled_risk_b8, pooled_y_any),
        "V1_relfg_stab_lt_005": compute_binary_auroc_auprc(pooled_risk_v1, pooled_y_mat),
        "V1_relfg_stab_lt_0": compute_binary_auroc_auprc(pooled_risk_v1, pooled_y_any),
        "entropy_delta_lt_005": compute_binary_auroc_auprc(pooled_ent_d, pooled_y_mat),
        "entropy_delta_lt_0": compute_binary_auroc_auprc(pooled_ent_d, pooled_y_any),
    }

    # Risk-coverage curve across coverage levels 100% down to 50%
    coverages = np.linspace(0.5, 1.0, 11).tolist()
    rc_curve: Dict[str, List[Dict[str, float]]] = {}
    for label, scores in [("B8 (adapter_l2_drift)", pooled_risk_b8), ("V1 (rel_fg + 1-ppDice)", pooled_risk_v1), ("entropy_delta", pooled_ent_d)]:
        sc = np.asarray(scores, dtype=np.float64)
        order = np.argsort(sc)  # ascending risk = accept lowest-risk slices first
        pts = []
        for cov in coverages:
            k = max(1, int(round(cov * len(order))))
            kept = order[:k]
            fin = np.zeros_like(pooled_gains)
            fin[kept] = pooled_gains[kept]
            pts.append({
                "coverage": round(float(cov), 2),
                "mean_final_slice_gain": round(float(np.mean(fin)), 5),
                "harm_rate_in_accepted_lt_005": round(float(np.mean(pooled_gains[kept] < -HARM_THRESHOLD)), 4),
            })
        rc_curve[label] = pts

    # Total runtimes
    runtime_table = {s: fold_summaries[s]["runtime_sec"] for s in OUTER_SITES}

    agg_payload = {
        "protocol": "FROZEN_OUTER_FOLD_PROTOCOL.md",
        "outer_sites": OUTER_SITES,
        "exploratory_site": "HK (reported separately)",
        "n_outer_patients": len(pids_5),
        "n_outer_eval_slices": len(outer_slice_rows),
        "macro_and_weighted_summary": macro_weighted_rows,
        "paired_comparisons_5folds": paired_5,
        "pooled_candidate_harm_detection": pooled_det,
        "risk_coverage_curves": rc_curve,
        "runtime_by_fold_sec": runtime_table,
    }
    (out_dir / "aggregate_statistics.json").write_text(json.dumps(agg_payload, indent=2), encoding="utf-8")

    # ---- Publication-quality figures ----
    # 1. Site-macro vs Patient-weighted Dice bar chart (B0-B8)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(METHODS))
    w = 0.36
    ax.bar(x - w / 2, [r["site_macro_dice"] for r in macro_weighted_rows], w, label="Site-Macro (5 outer folds)", color="#0891b2")
    ax.bar(x + w / 2, [r["patient_weighted_dice"] for r in macro_weighted_rows], w, label="Patient-Weighted (n=104)", color="#0f766e")
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS)
    ax.set_ylim(0.65, 0.96)
    ax.set_ylabel("Mean 3D Dice")
    ax.set_title("5-Fold Outer LOVO Prostate MRI: B0–B8 Mean 3D Dice (Label-Free)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "all_folds_dice_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Site x Method heatmap (5 outer + HK clearly marked exploratory)
    all_s_order = OUTER_SITES + ["HK"]
    mat = np.zeros((len(all_s_order), len(METHODS)))
    sr_map = {(r["site"], r["method"]): r["mean_3d_dice"] for r in site_rows}
    for i, s in enumerate(all_s_order):
        for j, m in enumerate(METHODS):
            mat[i, j] = sr_map[(s, m)]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(METHODS)))
    ax.set_xticklabels(METHODS)
    ax.set_yticks(np.arange(len(all_s_order)))
    ax.set_yticklabels([f"{s} (exploratory)" if s == "HK" else s for s in all_s_order])
    for i in range(len(all_s_order)):
        for j in range(len(METHODS)):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color="white" if mat[i, j] < mat.mean() else "black", fontsize=8)
    ax.axhline(4.5, color="red", linestyle="--", linewidth=1.6)
    ax.set_title("Cross-Site 3D Dice Heatmap (HK Separated Below Dashed Line as Exploratory)")
    fig.colorbar(im, ax=ax, label="Mean 3D Dice")
    plt.tight_layout()
    plt.savefig(fig_dir / "sitewise_b0_b8_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Forest plot of B8 paired differences (primary B8-B4 + secondaries)
    comps = ["B8_minus_B4", "B8_minus_B0", "B8_minus_B1", "B8_minus_B2", "B8_minus_B5", "B8_minus_B6", "B8_minus_B7"]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    y = np.arange(len(comps))
    for i, c in enumerate(comps):
        st = paired_5[c]
        lo, hi = st["ci95_bootstrap"]
        col = "#dc2626" if c == "B8_minus_B4" else "#0284c7"
        ax.errorbar(st["mean_diff"], i, xerr=[[st["mean_diff"] - lo], [hi - st["mean_diff"]]], fmt="o", color=col, capsize=4, lw=2)
    ax.axvline(0.0, color="black", linestyle="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("_minus_", " − ") + (" (PRIMARY)" if c == "B8_minus_B4" else "") for c in comps])
    ax.set_xlabel("Mean Paired 3D Dice Difference (95% Bootstrap CI, n=104)")
    ax.set_title("5-Fold Outer LOVO Paired Comparisons vs. SAFE-MedSAM V2 (B8)")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "paired_b8_comparisons_forest.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Risk-coverage curves (pooled 5 outer folds)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for label, pts in rc_curve.items():
        covs = [p["coverage"] * 100 for p in pts]
        axes[0].plot(covs, [p["mean_final_slice_gain"] for p in pts], marker="o", label=label)
        axes[1].plot(covs, [p["harm_rate_in_accepted_lt_005"] * 100 for p in pts], marker="s", label=label)
    axes[0].set_title("Risk-Coverage: Mean Final Slice Gain")
    axes[0].set_xlabel("Accepted Slice Coverage (%)")
    axes[0].set_ylabel("Mean Dice Gain vs B1")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Risk-Coverage: Harm Rate in Accepted Slices (<-0.005)")
    axes[1].set_xlabel("Accepted Slice Coverage (%)")
    axes[1].set_ylabel("Material Harm Rate (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "risk_coverage_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Negative transfer severity distribution (B4 vs B5 vs B6 vs B8 relative to B1)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    data_box = [[p_dice_5[m][p] - p_dice_5["B1"][p] for p in pids_5] for m in ("B2", "B3", "B4", "B5", "B6", "B7", "B8")]
    ax.boxplot(data_box, tick_labels=["B2", "B3", "B4", "B5", "B6", "B7", "B8"], showmeans=True)
    ax.axhline(0.0, color="black", linestyle="--", lw=1)
    ax.axhline(-HARM_THRESHOLD, color="red", linestyle=":", lw=1, label="Material harm (−0.005)")
    ax.set_ylabel("Patient 3D Dice Change vs B1")
    ax.set_title("Paired Adaptation Gain / Harm Distribution Across 104 Outer-Fold Patients")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "negative_transfer_severity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("AGGREGATION_COMPLETE:", out_dir)
    for r in macro_weighted_rows:
        print(
            f"  {r['method']}: macro={r['site_macro_dice']:.4f} | pw={r['patient_weighted_dice']:.4f} | "
            f"HD95={r['patient_weighted_hd95_mm']} | RB={r['site_macro_rollback_micro']:.3f} | "
            f"NT<0={r['patient_nt_lt_0']:.3f} | worst={r['worst_site']}({r['worst_site_dice']:.4f})"
        )
    print("PRIMARY B8_minus_B4:", json.dumps(paired_5["B8_minus_B4"]))


if __name__ == "__main__":
    main()
