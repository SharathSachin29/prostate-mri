"""Run B0 (zero-shot MedSAM) and B1 (source-trained adapter) baseline evaluation."""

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
    parser = argparse.ArgumentParser(description="Run B0 and B1 baselines.")
    parser.add_argument("--test-csv", type=str, required=True)
    parser.add_argument("--adapter-ckpt", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--prompt-mode", type=str, default="perturbed", choices=["perturbed", "oracle"])
    parser.add_argument("--bottleneck-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = get_paths()
    out_dir = Path(args.out_dir) if args.out_dir else paths.metrics_dir / "baselines"
    methods = ("B0", "B1") if args.adapter_ckpt else ("B0",)
    res = run_benchmark_suite(
        test_csv=args.test_csv,
        out_dir=out_dir,
        adapter_ckpt=args.adapter_ckpt,
        methods=methods,
        prompt_mode=args.prompt_mode,
        bottleneck_dim=args.bottleneck_dim,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
