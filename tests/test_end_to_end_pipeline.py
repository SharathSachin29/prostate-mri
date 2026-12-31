"""End-to-end engineering integration test covering preprocessing, training, B0-B5, and UI import."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_data import build_slice_manifest_and_cache, discover_records_from_directory
from src.evaluation import run_benchmark_suite
from src.models import SafeMedSAMModel, SourceAdapterTrainer, TrainConfig, load_medsam_model
from src.models.dataset import CardiacSliceDataset
from src.preprocessing import create_leave_one_vendor_out_splits, create_random_patient_splits
from torch.utils.data import DataLoader


class TestEndToEndPipeline(unittest.TestCase):
    """Verify full pipeline integration on synthetic NIfTI volumes (engineering test only)."""

    def test_end_to_end_pipeline_and_streamlit_startup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            raw_dir.mkdir()

            # Build 6 synthetic 4D NIfTI volumes across 2 vendors (3 patients per vendor)
            affine = np.diag([1.5, 1.5, 8.0, 1.0])
            rng = np.random.default_rng(42)
            rows_csv = ["External code,Vendor,Centre,ED,ES"]
            for v_idx, vendor in enumerate(["VendorA", "VendorB"]):
                for p in range(3):
                    pid = f"P{v_idx}{p}"
                    rows_csv.append(f"{pid},{vendor},C{v_idx},0,1")
                    vol = rng.normal(120.0, 30.0, size=(48, 48, 3, 2)).clip(0, 255).astype(np.float32)
                    lbl = np.zeros((48, 48, 3, 2), dtype=np.int16)
                    lbl[14:30, 14:30, :, :] = 1  # LV synthetic
                    lbl[12:14, 14:30, :, :] = 2  # MYO synthetic
                    vol[lbl > 0] += 80.0
                    nib.save(nib.Nifti1Image(vol, affine), str(raw_dir / f"{pid}_sa.nii.gz"))
                    nib.save(nib.Nifti1Image(lbl, affine), str(raw_dir / f"{pid}_sa_gt.nii.gz"))

            meta_csv = raw_dir / "mnms_dataset_info.csv"
            meta_csv.write_text("\n".join(rows_csv), encoding="utf-8")

            records = discover_records_from_directory(raw_dir, metadata_csv=meta_csv)
            self.assertEqual(len(records), 12)  # 6 patients * (ED + ES)

            # Random 72/8/20 split + LOVO split
            rand_splits = create_random_patient_splits(records, seed=42)
            lovo_splits = create_leave_one_vendor_out_splits(records, target_vendor="VendorB", val_fraction=0.2, seed=42)
            self.assertTrue(len(rand_splits["train"]) > 0 and len(rand_splits["test"]) > 0)
            self.assertEqual({r.vendor for r in lovo_splits["target_test"]}, {"VendorB"})

            splits_dir = tmp / "splits"
            summary = build_slice_manifest_and_cache(
                lovo_splits,
                processed_dir=tmp / "processed",
                embeddings_dir=tmp / "embeddings",
                splits_out_dir=splits_dir,
                structure_map={1: "LV", 2: "MYO"},
                cache_embeddings=True,
                min_free_reserve_gb=0.5,
            )
            self.assertGreater(summary["unique_slice_embeddings"], 0)

            train_ds = CardiacSliceDataset(splits_dir / "source_train_slices.csv", prompt_mode="perturbed")
            val_ds = CardiacSliceDataset(splits_dir / "source_val_slices.csv", prompt_mode="perturbed")
            train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

            medsam = load_medsam_model(freeze_all=True)
            model = SafeMedSAMModel(medsam, bottleneck_dim=64)
            ckpt_dir = tmp / "checkpoints"
            trainer = SourceAdapterTrainer(
                model,
                TrainConfig(epochs=2, lr=1e-3, grad_accum_steps=2, seed=42),
                output_dir=ckpt_dir,
            )
            fit_res = trainer.fit(train_loader, val_loader)
            self.assertTrue(Path(fit_res["best_checkpoint"]).is_file())

            eval_out = tmp / "eval"
            bench = run_benchmark_suite(
                test_csv=splits_dir / "target_test_slices.csv",
                out_dir=eval_out,
                adapter_ckpt=fit_res["best_checkpoint"],
                val_csv=splits_dir / "source_val_slices.csv",
                methods=("B0", "B1", "B2", "B3", "B4", "B5"),
                prompt_mode="perturbed",
                tta_steps=2,
            )
            self.assertEqual([r["method"] for r in bench["summary"]], ["B0", "B1", "B2", "B3", "B4", "B5"])
            self.assertTrue((eval_out / "method_comparison_summary.csv").is_file())
            self.assertTrue((eval_out / "b0_b5_comparison.png").is_file())

        # Verify Streamlit app imports cleanly without syntax or import errors
        proc = subprocess.run(
            [sys.executable, "-c", "import app.app; print('APP_IMPORT_OK')"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("APP_IMPORT_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
