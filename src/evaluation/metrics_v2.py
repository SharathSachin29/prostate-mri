"""SAFE-MedSAM V2 evaluation metrics: separates candidate harm detection from final outcome.

Preserves src/evaluation/metrics.py completely untouched.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_binary_auroc_auprc(
    risk_scores: Sequence[float],
    is_harm: Sequence[int | bool],
) -> Dict[str, Optional[float]]:
    """Compute AUROC & AUPRC where label=1 means harm and higher score means higher risk.

    Returns ``None`` cleanly for single-class or empty inputs.
    """
    s = np.asarray(risk_scores, dtype=np.float64)
    y = np.asarray(is_harm, dtype=np.int32)
    mask = np.isfinite(s)
    s, y = s[mask], y[mask]
    if s.size == 0 or s.shape != y.shape or len(np.unique(y)) < 2:
        return {
            "auroc": None,
            "auprc": None,
            "n_samples": int(s.size),
            "n_positive": int(np.sum(y == 1)) if s.size else 0,
            "n_negative": int(np.sum(y == 0)) if s.size else 0,
        }
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "n_samples": int(s.size),
        "n_positive": int(np.sum(y == 1)),
        "n_negative": int(np.sum(y == 0)),
    }


def patient_clustered_bootstrap_correlation(
    patient_ids: Sequence[str],
    x_values: Sequence[float],
    y_values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Pearson/Spearman correlation with 95% CI via patient-clustered bootstrap."""
    pids = np.asarray([str(p) for p in patient_ids])
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    pids, x, y = pids[valid], x[valid], y[valid]

    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {
            "n_slices": int(x.size),
            "n_patients": int(len(np.unique(pids))),
            "pearson_r": None,
            "spearman_rho": None,
            "spearman_cluster_ci95": None,
            "pearson_cluster_ci95": None,
        }

    pr = float(stats.pearsonr(x, y).statistic)
    sr = float(stats.spearmanr(x, y).statistic)

    by_p: Dict[str, np.ndarray] = {}
    for p in sorted(set(pids.tolist())):
        by_p[p] = np.where(pids == p)[0]
    p_keys = list(by_p.keys())
    rng = np.random.default_rng(seed)

    boot_p: List[float] = []
    boot_s: List[float] = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(p_keys), size=len(p_keys))
        idxs = np.concatenate([by_p[p_keys[k]] for k in chosen])
        xb, yb = x[idxs], y[idxs]
        if np.std(xb) == 0 or np.std(yb) == 0:
            continue
        boot_p.append(float(stats.pearsonr(xb, yb).statistic))
        boot_s.append(float(stats.spearmanr(xb, yb).statistic))

    p_ci = [float(np.percentile(boot_p, 2.5)), float(np.percentile(boot_p, 97.5))] if boot_p else None
    s_ci = [float(np.percentile(boot_s, 2.5)), float(np.percentile(boot_s, 97.5))] if boot_s else None

    return {
        "n_slices": int(x.size),
        "n_patients": int(len(p_keys)),
        "pearson_r": round(pr, 4),
        "spearman_rho": round(sr, 4),
        "pearson_cluster_ci95": [round(v, 4) for v in p_ci] if p_ci else None,
        "spearman_cluster_ci95": [round(v, 4) for v in s_ci] if s_ci else None,
    }


def patient_paired_bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired mean/median difference, 95% bootstrap CI, t-CI, Wilcoxon, and Cohen's dz."""
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0}
    mean_v = float(np.mean(arr))
    med_v = float(np.median(arr))
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[boot_idx].mean(axis=1)
    boot_ci = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    if n >= 2 and std_v > 0:
        se = std_v / np.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        t_ci = [mean_v - t_crit * se, mean_v + t_crit * se]
        t_p = float(stats.ttest_1samp(arr, 0.0).pvalue)
        dz = mean_v / std_v
    else:
        t_ci = [mean_v, mean_v]
        t_p = 1.0
        dz = 0.0

    w_p = float(stats.wilcoxon(arr).pvalue) if (n >= 2 and np.any(arr != 0)) else 1.0

    return {
        "n": n,
        "mean_diff": round(mean_v, 5),
        "median_diff": round(med_v, 5),
        "std_diff": round(std_v, 5),
        "cohens_dz": round(dz, 3),
        "ci95_bootstrap": [round(v, 5) for v in boot_ci],
        "ci95_t": [round(v, 5) for v in t_ci],
        "ttest_p": round(t_p, 4),
        "wilcoxon_p": round(w_p, 4),
        "improved": int(np.sum(arr > 0)),
        "harmed": int(np.sum(arr < 0)),
        "unchanged": int(np.sum(arr == 0)),
    }


def compute_gate_evaluation_summary(
    slice_records: Sequence[Dict[str, Any]],
    harm_threshold: float = 0.005,
) -> Dict[str, Any]:
    """Evaluate safety gate strictly separating candidate harm from post-rollback outcome.

    Each record in ``slice_records`` must contain:
      - ``patient_id``, ``pre_dice``, ``cand_dice``, ``final_dice``
      - ``cand_risk_score`` (higher = higher risk, computed BEFORE rollback)
      - ``accepted`` (bool), ``rolled_back`` (bool)
      - ``has_gt`` (bool, optional; defaults True)
    """
    n_eval = len(slice_records)
    if n_eval == 0:
        return {"n_eval_slices": 0}

    gt_records = [r for r in slice_records if r.get("has_gt", True)]
    accepted = [r for r in slice_records if r["accepted"]]
    rejected = [r for r in slice_records if r["rolled_back"]]

    cand_gains = np.array([float(r["cand_dice"]) - float(r["pre_dice"]) for r in slice_records])
    final_gains = np.array([float(r["final_dice"]) - float(r["pre_dice"]) for r in slice_records])
    cand_risks = np.array([float(r["cand_risk_score"]) for r in slice_records])

    # Candidate-harm labels (BEFORE rollback) for AUROC / AUPRC
    y_cand_any = (cand_gains < 0.0).astype(np.int32)
    y_cand_mat = (cand_gains < -abs(harm_threshold)).astype(np.int32)
    det_any = compute_binary_auroc_auprc(cand_risks, y_cand_any)
    det_mat = compute_binary_auroc_auprc(cand_risks, y_cand_mat)

    # Gate decision confusion matrix against candidate harm/benefit
    harm_mat = [r for r in slice_records if (float(r["cand_dice"]) - float(r["pre_dice"])) < -abs(harm_threshold)]
    ben_mat = [r for r in slice_records if (float(r["cand_dice"]) - float(r["pre_dice"])) > abs(harm_threshold)]
    harm_any = [r for r in slice_records if (float(r["cand_dice"]) - float(r["pre_dice"])) < 0.0]
    ben_any = [r for r in slice_records if (float(r["cand_dice"]) - float(r["pre_dice"])) > 0.0]

    fn_harm_any = sum(1 for r in harm_any if r["accepted"])
    fp_ben_any = sum(1 for r in ben_any if r["rolled_back"])
    fn_harm_mat = sum(1 for r in harm_mat if r["accepted"])
    fp_ben_mat = sum(1 for r in ben_mat if r["rolled_back"])

    # Macro patient-averaged rollback rate
    by_pat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in slice_records:
        by_pat[str(r["patient_id"])].append(r)
    pat_rb_rates = [float(np.mean([x["rolled_back"] for x in items])) for items in by_pat.values()]

    # Harm severity (final post-gate negative Dice changes)
    fin_neg = final_gains[final_gains < 0.0]
    cand_neg = cand_gains[cand_gains < 0.0]

    return {
        "n_eval_slices": n_eval,
        "n_gt_pos_slices": len(gt_records),
        "n_patients": len(by_pat),
        "harm_threshold": abs(harm_threshold),
        "acceptance_rate_micro": round(len(accepted) / n_eval, 4),
        "rollback_rate_micro": round(len(rejected) / n_eval, 4),
        "rollback_count": len(rejected),
        "rollback_rate_macro_patient": round(float(np.mean(pat_rb_rates)), 4),
        "slice_cand_neg_transfer_lt_0": round(float(np.mean(cand_gains < 0.0)), 4),
        "slice_final_neg_transfer_lt_0": round(float(np.mean(final_gains < 0.0)), 4),
        "slice_final_neg_transfer_lt_thr": round(float(np.mean(final_gains < -abs(harm_threshold))), 4),
        "false_accept_harm_rate_any": round(fn_harm_any / len(harm_any), 4) if harm_any else None,
        "false_reject_beneficial_rate_any": round(fp_ben_any / len(ben_any), 4) if ben_any else None,
        "false_accept_harm_rate_mat": round(fn_harm_mat / len(harm_mat), 4) if harm_mat else None,
        "false_reject_beneficial_rate_mat": round(fp_ben_mat / len(ben_mat), 4) if ben_mat else None,
        "cand_mean_slice_gain": round(float(np.mean(cand_gains)), 5),
        "final_mean_slice_gain": round(float(np.mean(final_gains)), 5),
        "cand_harm_severity_mean": round(float(np.mean(cand_neg)), 5) if cand_neg.size else 0.0,
        "final_harm_severity_mean": round(float(np.mean(fin_neg)), 5) if fin_neg.size else 0.0,
        "final_harm_severity_worst": round(float(np.min(fin_neg)), 5) if fin_neg.size else 0.0,
        "candidate_harm_detection_lt_0": {
            "auroc": round(det_any["auroc"], 4) if det_any["auroc"] is not None else None,
            "auprc": round(det_any["auprc"], 4) if det_any["auprc"] is not None else None,
            "n_positive": det_any["n_positive"],
            "n_negative": det_any["n_negative"],
        },
        "candidate_harm_detection_lt_thr": {
            "auroc": round(det_mat["auroc"], 4) if det_mat["auroc"] is not None else None,
            "auprc": round(det_mat["auprc"], 4) if det_mat["auprc"] is not None else None,
            "n_positive": det_mat["n_positive"],
            "n_negative": det_mat["n_negative"],
        },
    }
