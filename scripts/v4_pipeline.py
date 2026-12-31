#!/usr/bin/env python
"""Versioned SAFE-MedSAM V4 CLI. Preserves V1, V2, and V3 completely untouched."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from src.v3.integrity import SITES, read_json, write_json
from src.v4 import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=("fill-cache", "prepare", "train", "calibrate", "infer", "evaluate", "aggregate", "param-ablation", "seed-ablation"),
    )
    p.add_argument("--run-id", default="v4-001")
    p.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--modes", default="all", help="'all' or comma-separated modes")
    p.add_argument("--dims", nargs="+", type=int, default=[16, 32, 128])
    p.add_argument("--seeds", nargs="+", type=int, default=[43, 44])
    a = p.parse_args()

    if a.stage == "fill-cache":
        run.fill_missing_embeddings(a.sites)
        return
    if a.stage == "aggregate":
        from configs.paths import get_paths
        out = get_paths().project_root / "runs" / "v4" / a.run_id
        reports = {
            s: {
                "summary": read_json(out / s / "evaluation.json")["summary"],
                "localization": read_json(out / s / "evaluation.json")["localization"],
                "gate": read_json(out / s / "evaluation.json")["gate"],
                "candidate_auroc": read_json(out / s / "evaluation.json")["candidate_auroc"],
                "candidate_auprc": read_json(out / s / "evaluation.json")["candidate_auprc"],
            }
            for s in a.sites
            if (out / s / "evaluation.json").is_file()
        }
        write_json(out / "cross_site_summary.json", reports)
        print("Aggregated", list(reports.keys()))
        return

    for site in a.sites:
        root = run.v4_root_for(a.run_id, site)
        if a.stage == "prepare":
            run.prepare(root, site, a.seed, a.epochs, a.modes)
        elif a.stage == "train":
            run.train_stage(root, site)
        elif a.stage == "calibrate":
            run.calibrate_stage(root, site)
        elif a.stage == "infer":
            run.infer_stage(root, site)
        elif a.stage == "evaluate":
            run.evaluate_stage(root, site)
        elif a.stage == "param-ablation":
            run.param_ablation(root, site, tuple(a.dims))
        elif a.stage == "seed-ablation":
            run.seed_ablation(root, site, tuple(a.seeds))


if __name__ == "__main__":
    main()
