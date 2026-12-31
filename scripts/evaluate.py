"""Run full B0–B5 experimental evaluation on an untouched test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.evaluation import run_benchmark_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate B0-B5 on test split.")
    parser.add_argument("--test-csv", type=str, required=True)
    parser.add_argument("--adapter-ckpt", type=str, required=True)
    parser.add_argument("--val-csv", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--prompt-mode", type=str, default="perturbed", choices=["perturbed", "oracle"])
    parser.add_argument("--tta-steps", type=int, default=3)
    parser.add_argument("--tta-lr", type=float, default=5e-4)
    parser.add_argument("--bottleneck-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = get_paths()
    out_dir = Path(args.out_dir) if args.out_dir else paths.metrics_dir / "full_eval"
    res = run_benchmark_suite(
        test_csv=args.test_csv,
        out_dir=out_dir,
        adapter_ckpt=args.adapter_ckpt,
        val_csv=args.val_csv,
        methods=("B0", "B1", "B2", "B3", "B4", "B5"),
        prompt_mode=args.prompt_mode,
        bottleneck_dim=args.bottleneck_dim,
        tta_steps=args.tta_steps,
        tta_lr=args.tta_lr,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
