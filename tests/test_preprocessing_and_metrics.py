"""Phase 3 & 4 unit tests: NIfTI preprocessing, leakage checks, cache budget, and metrics."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    aggregate_patient_metrics,
    compute_adaptation_gain,
    compute_dice,
    compute_failure_detection_auroc,
    compute_hd95,
    compute_negative_transfer_rate,
    paired_adaptation_harm_summary,
)
from src.preprocessing import (
    PatientRecord,
    assert_no_patient_or_vendor_leakage,
    check_storage_budget,
    compute_oracle_box_from_mask,
    create_leave_one_vendor_out_splits,
    estimate_embedding_cache_bytes,
    extract_cardiac_phase,
    load_nifti_volume,
    normalize_mri_slice,
    perturb_bounding_box,
    read_manifest_csv,
    resize_slice_and_label,
    verify_image_label_alignment,
    verify_manifest_files,
    write_manifest_csv,
)


class TestPreprocessingAndMetrics(unittest.TestCase):
    """Tests for Phase 3 preprocessing and Phase 4 evaluation metrics."""

    def test_nifti_loading_alignment_phase_and_resize(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            affine = np.diag([1.25, 1.25, 8.0, 1.0])
            img_4d = np.random.default_rng(0).uniform(0, 500, size=(32, 32, 4, 3)).astype(np.float32)
            lbl_4d = np.zeros((32, 32, 4, 3), dtype=np.int16)
            lbl_4d[10:20, 12:22, 1, 0] = 1
            lbl_4d[8:22, 10:24, 1, 0] = np.where(lbl_4d[8:22, 10:24, 1, 0] == 1, 1, 2)
            lbl_4d[12:18, 22:26, 1, 0] = 3

            img_path = tmp / "case_sa.nii.gz"
            lbl_path = tmp / "case_sa_gt.nii.gz"
            nib.save(nib.Nifti1Image(img_4d, affine), str(img_path))
            nib.save(nib.Nifti1Image(lbl_4d, affine), str(lbl_path))

            vol_img = load_nifti_volume(img_path)
            vol_lbl = load_nifti_volume(lbl_path)
            verify_image_label_alignment(vol_img, vol_lbl)
            self.assertAlmostEqual(vol_img.voxel_spacing[0], 1.25, places=4)
            self.assertAlmostEqual(vol_img.voxel_spacing[2], 8.0, places=4)

            vol_ed = extract_cardiac_phase(vol_img.data, phase_idx=0)
            lbl_ed = extract_cardiac_phase(vol_lbl.data, phase_idx=0)
            self.assertEqual(vol_ed.shape, (32, 32, 4))

            norm_slice = normalize_mri_slice(vol_ed[:, :, 1], as_uint8=True)
            self.assertEqual(norm_slice.dtype, np.uint8)

            img_1024, lbl_1024 = resize_slice_and_label(
                norm_slice, lbl_ed[:, :, 1], target_size=256, cast_uint8=True
            )
            self.assertEqual(img_1024.shape, (256, 256, 3))
            self.assertEqual(set(np.unique(lbl_1024).tolist()), {0, 1, 2, 3})

            oracle_box = compute_oracle_box_from_mask((lbl_1024 == 1).astype(np.uint8))
            self.assertIsNotNone(oracle_box)
            pert_box = perturb_bounding_box(
                oracle_box, (256, 256), rng=np.random.default_rng(7)
            )
            self.assertLess(pert_box[0], pert_box[2])
            self.assertLess(pert_box[1], pert_box[3])

            # Mismatched affine should raise ValueError
            bad_lbl_path = tmp / "bad_lbl.nii.gz"
            nib.save(nib.Nifti1Image(lbl_4d, np.diag([2.0, 2.0, 8.0, 1.0])), str(bad_lbl_path))
            bad_lbl = load_nifti_volume(bad_lbl_path)
            with self.assertRaises(ValueError):
                verify_image_label_alignment(vol_img, bad_lbl)

    def test_patient_vendor_splits_and_leakage_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            records = []
            for v_idx, vendor in enumerate(["VendorA", "VendorB", "VendorC"]):
                for p in range(5):
                    pid = f"{vendor}_P{p:02d}"
                    for phase in ("ED", "ES"):
                        ip = tmp / f"{pid}_{phase}.nii.gz"
                        lp = tmp / f"{pid}_{phase}_gt.nii.gz"
                        ip.write_bytes(b"dummy")
                        lp.write_bytes(b"dummy")
                        records.append(
                            PatientRecord(
                                patient_id=pid,
                                vendor=vendor,
                                center=f"C{v_idx}",
                                phase=phase,
                                image_path=str(ip),
                                label_path=str(lp),
                            )
                        )
            manifest_csv = write_manifest_csv(records, tmp / "manifest.csv")
            loaded = read_manifest_csv(manifest_csv)
            self.assertEqual(verify_manifest_files(loaded), [])

            splits = create_leave_one_vendor_out_splits(
                loaded, target_vendor="VendorC", val_fraction=0.2, seed=42
            )
            assert_no_patient_or_vendor_leakage(splits, held_out_vendor="VendorC")

            # Verify multiple phases of the same patient stay in the same split
            train_pts = {r.patient_id for r in splits["source_train"]}
            val_pts = {r.patient_id for r in splits["source_val"]}
            self.assertEqual(train_pts & val_pts, set())
            self.assertEqual({r.vendor for r in splits["target_test"]}, {"VendorC"})

            # Verify leakage guard catches intentional overlap
            bad_splits = dict(splits)
            bad_splits["source_val"] = list(splits["source_val"]) + [splits["source_train"][0]]
            with self.assertRaises(AssertionError):
                assert_no_patient_or_vendor_leakage(bad_splits, held_out_vendor="VendorC")

    def test_embedding_cache_storage_estimator(self) -> None:
        est = estimate_embedding_cache_bytes(num_slices=1000, dtype="float16")
        self.assertAlmostEqual(est["mb_per_slice"], 2.0, places=4)
        budget = check_storage_budget(PROJECT_ROOT, est["estimated_total_bytes"])
        self.assertIn("free_gb", budget)
        self.assertTrue(budget["fits_within_budget"])

    def test_dice_hd95_and_adaptation_metrics(self) -> None:
        # Exact Dice check: 2x2 and shifted 2x2 overlapping by 1x2 -> inter=2, union=4+4 -> Dice=0.5
        a = np.zeros((10, 10, 1), dtype=np.uint8)
        b = np.zeros((10, 10, 1), dtype=np.uint8)
        a[2:4, 2:4, 0] = 1
        b[2:4, 3:5, 0] = 1
        self.assertAlmostEqual(compute_dice(a, b)["dice"], 0.5, places=6)

        # Empty mask handling
        empty = np.zeros((8, 8, 2), dtype=np.uint8)
        self.assertEqual(compute_dice(empty, empty)["empty_status"], "both_empty")
        self.assertEqual(compute_dice(empty, a[:8, :8, :1].repeat(2, axis=2))["dice"], 0.0)
        self.assertTrue(np.isnan(compute_hd95(empty, np.ones((8, 8, 2)))["hd95"]))

        # Physical-spacing HD95: 3D solid cube shifted by 2 voxels along axis 0 with spacing (3.0, 1.0, 1.0)
        gt = np.zeros((20, 20, 20), dtype=np.uint8)
        pred = np.zeros((20, 20, 20), dtype=np.uint8)
        gt[5:12, 5:12, 5:12] = 1
        pred[7:14, 5:12, 5:12] = 1
        hd = compute_hd95(pred, gt, voxel_spacing=(3.0, 1.0, 1.0))["hd95"]
        self.assertAlmostEqual(hd, 6.0, places=4)

        # Adaptation gain, negative transfer, AUROC, and patient aggregation
        base = [0.70, 0.80, 0.60, 0.75]
        adap = [0.78, 0.72, 0.65, 0.74]
        gains = compute_adaptation_gain(adap, base)
        self.assertAlmostEqual(float(gains[0]), 0.08, places=6)
        self.assertAlmostEqual(compute_negative_transfer_rate(gains, harm_threshold=0.0), 0.5, places=6)

        summary = paired_adaptation_harm_summary(base, adap, harm_threshold=0.0)
        self.assertEqual(summary["improved_count"], 2)
        self.assertEqual(summary["harmed_count"], 2)

        auroc = compute_failure_detection_auroc([0.1, 0.9, 0.2, 0.8], [0, 1, 0, 1])
        self.assertAlmostEqual(auroc, 1.0, places=6)
        self.assertIsNone(compute_failure_detection_auroc([0.1, 0.2], [0, 0]))

        agg = aggregate_patient_metrics(
            [
                {"patient_id": "P1", "dice": 0.8, "hd95": 4.0},
                {"patient_id": "P1", "dice": 0.6, "hd95": 6.0},
                {"patient_id": "P2", "dice": 0.9, "hd95": 2.0},
            ]
        )
        self.assertAlmostEqual(agg["per_patient"]["P1"]["dice"], 0.7, places=6)
        self.assertAlmostEqual(agg["cohort_summary"]["dice"]["mean"], 0.8, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
