#!/usr/bin/env python
"""CPU-only statistical significance analysis for SAFE-MedSAM V4 Option B.

Computes paired patient bootstrap 95% CIs (10,000 resamples), paired t-test,
Wilcoxon signed-rank test, Holm-Bonferroni adjusted p-values, Cohen's dz,
and site-macro summary statistics across all evaluated sites.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import stats

from configs.paths import get_paths
from src.v3.integrity import SITES, write_json


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return adj


def paired_stats(a: np.ndarray, b: np.ndarray, seed: int = 42, n_boot: int = 10000) -> Dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ci = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    dz = float(d.mean() / sd) if sd > 1e-12 else 0.0
    t_p = float(stats.ttest_1samp(d, 0.0).pvalue) if n > 1 and sd > 1e-12 else 1.0
    try:
        w_p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        w_p = 1.0
    return {
        "n": int(n),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "std_diff": sd,
        "cohens_dz": dz,
        "ci95_bootstrap": [float(ci[0]), float(ci[1])],
        "ttest_p": t_p,
        "wilcoxon_p": w_p,
        "improved": int((d > 0).sum()),
        "harmed": int((d < 0).sum()),
        "tied": int((d == 0).sum()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v4-001")
    p.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    a = p.parse_args()

    base = get_paths().project_root / "runs" / "v4" / a.run_id
    by_method_all: Dict[str, List[float]] = {}
    by_site_summary = {}
    present_sites = []
    for s in a.sites:
        ep = base / s / "evaluation.json"
        if not ep.is_file():
            continue
        present_sites.append(s)
        ev = json.loads(ep.read_text())
        by_site_summary[s] = {
            m: ev["summary"][m]["patient_macro"]["dice"] for m in ev["summary"]
        }
        for pt in ev["patients"]:
            for m, mt in pt["methods"].items():
                by_method_all.setdefault(m, []).append(mt["dice"])

    if not present_sites:
        print("No completed evaluation.json files found.")
        return

    pairs: List[Tuple[str, str]] = [
        ("B11", "B9"),
        ("B15", "B9"),
        ("B14", "B9"),
        ("B14", "B11"),
        ("B15", "B11"),
        ("B11", "B10"),
        ("B11", "B11_ENT"),
        ("B11", "B11_CONS"),
        ("B11", "B11_NO_ROI"),
        ("B11", "B11_NO_ANCHOR"),
        ("B9", "L0_REFERENCE"),
        ("B9", "B0_V4BOX"),
        ("LOC_ONLY_IMPROVEMENT", "L0_REFERENCE"),
    ]
    valid_pairs = [(x, y) for x, y in pairs if x in by_method_all and y in by_method_all]
    comp_list = []
    for x, y in valid_pairs:
        st = paired_stats(np.array(by_method_all[x]), np.array(by_method_all[y]))
        comp_list.append({"comparison": f"{x}_minus_{y}", **st})

    t_adj = holm_bonferroni([c["ttest_p"] for c in comp_list])
    w_adj = holm_bonferroni([c["wilcoxon_p"] for c in comp_list])
    for c, ta, wa in zip(comp_list, t_adj, w_adj):
        c["ttest_p_holm"] = ta
        c["wilcoxon_p_holm"] = wa

    site_macro = {
        m: float(np.mean([by_site_summary[s][m] for s in present_sites if m in by_site_summary[s]]))
        for m in by_method_all
    }
    out = {
        "run_id": a.run_id,
        "sites": present_sites,
        "n_patients_total": len(next(iter(by_method_all.values()))),
        "site_macro_dice": site_macro,
        "patient_weighted_dice": {m: float(np.mean(v)) for m, v in by_method_all.items()},
        "per_site_dice": by_site_summary,
        "paired_comparisons": comp_list,
    }
    out_p = base / "statistical_analysis.json"
    write_json(out_p, out)
    print(f"Saved statistical analysis ({len(present_sites)} sites, n={out['n_patients_total']}): {out_p}")
    for c in comp_list:
        print(f"  {c['comparison']:30s} diff={c['mean_diff']:+.4f} CI={[round(v,4) for v in c['ci95_bootstrap']]} p_w_holm={c['wilcoxon_p_holm']:.4g}")


if __name__ == "__main__":
    main()
