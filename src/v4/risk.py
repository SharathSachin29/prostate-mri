"""V4 risk estimator: fixes cross-site class-imbalance / intercept OOF AUROC collapse.

Diagnostic finding (source-only, v3-003/BIDMC, zero target labels):
  Under 4.2% minority harm rate across 5 source sites, LogisticRegression(class_weight=None)
  produced per-site OOF AUROCs of 0.608-0.975 (mean 0.855) yet pooled OOF AUROC of 0.3057
  due to cross-site intercept shift (Simpson's paradox). Setting class_weight="balanced"
  aligns per-site decision scales and raises pooled OOF AUROC to 0.9001 (site mean 0.858)
  while keeping the strict >=0.65 / min-site >=0.50 criteria unchanged (so HK remains
  honestly disabled at 0.561).

NOTE: class_weight="balanced" shifts absolute probabilities toward balanced-class odds;
scores are used strictly for source-calibrated ranking/coverage thresholding, not as
unadjusted clinical probabilities.
"""
from __future__ import annotations

from src.v3.risk import FEATURES, GROUPS, decide, matched_random, score, validate_source_rows


def fit_risk_v4(rows, held_out, *, class_weight="balanced", C=0.1, min_oof_auc=0.65, min_site_auc=0.50):
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    validate_source_rows(rows, held_out)
    gains = np.array([r["gain"] for r in rows], dtype=np.float64)
    labels = (gains < -0.005).astype(int)
    sites = np.array([r["site"] for r in rows])
    pids = np.array([r["patient_id"] for r in rows])
    weights = np.array([1.0 / (pids == p).sum() for p in pids], dtype=np.float64)

    uniq_sites = sorted(set(sites))
    site_stats = {}
    for s in uniq_sites:
        m = sites == s
        site_stats[str(s)] = {
            "n_slices": int(m.sum()),
            "n_harmful": int(labels[m].sum()),
            "harm_rate": float(labels[m].mean()),
            "mean_gain": float(gains[m].mean()),
        }

    if len(uniq_sites) < 3 or len(set(labels)) < 2:
        return {
            "enabled": False,
            "version": "v4",
            "class_weight": class_weight,
            "reason": "insufficient_sites_or_labels",
            "site_stats": site_stats,
            "audit": [],
        }

    def _fit(x, y, w):
        sc = StandardScaler().fit(x, sample_weight=w)
        lr = LogisticRegression(C=C, max_iter=500, class_weight=class_weight)
        lr.fit(sc.transform(x), y, sample_weight=w)
        return sc, lr

    diagnostic = []
    for f in FEATURES:
        x = np.array([r["features"][f] for r in rows], dtype=np.float64)
        auc = float(roc_auc_score(labels, x))
        ap = float(average_precision_score(labels, x))
        rho = float(spearmanr(x, gains).statistic)
        site_diag = {
            str(site): float(roc_auc_score(labels[sites == site], x[sites == site]))
            for site in uniq_sites
            if len(set(labels[sites == site])) == 2
        }
        diagnostic.append({
            "feature": f,
            "raw_auroc": auc,
            "raw_auprc": ap,
            "spearman": rho if np.isfinite(rho) else None,
            "site_auc": site_diag,
            "site_mean_auroc": float(np.mean(list(site_diag.values()))) if site_diag else None,
        })

    base_harm = float(np.average(labels, weights=weights))
    audit = []
    candidates = []
    for group in GROUPS:
        x = np.array([[r["features"][f] for f in group] for r in rows], dtype=np.float64)
        oof = np.full(len(rows), np.nan, dtype=np.float64)
        per_site = {}
        for site in uniq_sites:
            tr = sites != site
            va = ~tr
            if len(set(labels[tr])) < 2:
                continue
            sc, lr = _fit(x[tr], labels[tr], weights[tr])
            oof[va] = lr.predict_proba(sc.transform(x[va]))[:, 1]
            if len(set(labels[va])) == 2:
                per_site[str(site)] = float(roc_auc_score(labels[va], oof[va]))
        if not np.isfinite(oof).all() or len(per_site) < 2:
            continue
        pooled_w = float(roc_auc_score(labels, oof, sample_weight=weights))
        pooled_u = float(roc_auc_score(labels, oof))
        site_mean = float(np.mean(list(per_site.values())))
        min_s = float(min(per_site.values()))
        ap = float(average_precision_score(labels, oof, sample_weight=weights))

        curves = []
        for coverage in (0.25, 0.50, 0.75, 0.90):
            th = float(np.quantile(oof, coverage))
            ace = oof <= th
            gain = float(np.average(gains * ace, weights=weights))
            harm = float(np.average((gains < -0.005) * ace, weights=weights))
            curves.append({
                "coverage": float(ace.mean()),
                "threshold": th,
                "net_gain": gain,
                "material_harm_rate": harm,
            })

        audit.append({
            "features": list(group),
            "auroc": pooled_w,
            "auroc_unweighted": pooled_u,
            "site_mean_auroc": site_mean,
            "min_site_auroc": min_s,
            "auprc": ap,
            "site_auc": per_site,
            "curve": curves,
        })

        # Strict pre-registered criteria: pooled AND site-macro must both clear min_oof_auc,
        # every estimable source site >= min_site_auc, positive net gain, and lower harm than random.
        valid = [
            c for c in curves
            if c["net_gain"] > 0.0 and c["material_harm_rate"] < base_harm * c["coverage"]
        ]
        if pooled_w >= min_oof_auc and site_mean >= min_oof_auc and min_s >= min_site_auc and valid:
            best_c = max(valid, key=lambda r: r["net_gain"])
            candidates.append((site_mean, pooled_w, best_c, group, x))

    if not candidates:
        return {
            "enabled": False,
            "version": "v4",
            "class_weight": class_weight,
            "reason": "source_oof_gate_criteria_failed",
            "base_harm_rate": base_harm,
            "site_stats": site_stats,
            "audit": audit,
            "feature_audit": diagnostic,
        }

    site_mean, pooled_w, best_c, group, x = max(
        candidates, key=lambda m: (m[0], m[1], m[2]["net_gain"])
    )
    sc, lr = _fit(x, labels, weights)
    return {
        "enabled": True,
        "version": "v4",
        "class_weight": class_weight,
        "probability_calibration_note": (
            "class_weight='balanced' yields balanced-odds ranking scores, not unadjusted probabilities."
        ),
        "features": list(group),
        "mean": sc.mean_.tolist(),
        "scale": sc.scale_.tolist(),
        "coef": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
        "threshold": best_c["threshold"],
        "expected_source_coverage": best_c["coverage"],
        "expected_source_net_gain": best_c["net_gain"],
        "source_oof_auc": pooled_w,
        "source_site_mean_auc": site_mean,
        "base_harm_rate": base_harm,
        "site_stats": site_stats,
        "audit": audit,
        "feature_audit": diagnostic,
    }
