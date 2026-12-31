"""CPU-only verification suite for SAFE-MedSAM V4 targeted fixes.

Strictly CPU-only (safe with CUDA_VISIBLE_DEVICES=""). Never reads held-out target labels,
never modifies V1/V2/V3 artifacts, and verifies v3-003 code_identity() remains intact.
"""
from __future__ import annotations

import json
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.preprocessing.nifti_utils import perturb_bounding_box
from src.v3.integrity import verify_baseline
from src.v3.run import code_identity
from src.v4.adapter_cfg import build_site_oof_splits, sample_prompt_v4, select_adapter_v4
from src.v4.data import estimate_storage_gib, make_embedding_identity_v4, preprocess_slice_cv2
from src.v4.locator_cfg import locator_score_v4, recover_boxes_v4, select_locator_v4
from src.v4.risk import fit_risk_v4
from src.v4.tta_select import select_tta_config_v4

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class _Cfg:
    steps: int
    lr: float
    lambda_e: float
    lambda_c: float
    lambda_r: float
    roi: bool
    seed: int


class TestV4CPUFixes(unittest.TestCase):
    def test_v3_003_code_identity_and_baseline_preserved(self):
        b = verify_baseline(ROOT)
        self.assertEqual(b["protected_count"], 203)
        self.assertEqual(b["changed"], [])
        cur_code = code_identity()
        for site in ("HK", "BIDMC"):
            id_path = ROOT / "runs" / "v3" / "v3-003" / site / "identity.json"
            if id_path.is_file():
                ident = json.loads(id_path.read_text())
                self.assertEqual(
                    ident["configuration"]["code_sha256"],
                    cur_code,
                    f"v3-003/{site} code_sha256 invalidated!",
                )

    def test_risk_v4_fixes_bidmc_source_oof_collapse(self):
        p = ROOT / "runs" / "v3" / "v3-003" / "BIDMC" / "source_candidate_rows.json"
        if not p.is_file():
            self.skipTest("v3-003 BIDMC source_candidate_rows.json not found")
        rows = json.loads(p.read_text())
        res = fit_risk_v4(rows, held_out="BIDMC", class_weight="balanced")
        self.assertIn("audit", res)
        n3 = next(a for a in res["audit"] if len(a["features"]) == 3)
        # Confirmed fix: balanced weights resolve cross-site intercept shift (0.3057 -> ~0.9001)
        self.assertGreater(n3["auroc"], 0.85)
        self.assertGreater(n3["site_mean_auroc"], 0.80)
        self.assertGreaterEqual(n3["min_site_auroc"], 0.50)

    def test_risk_v4_keeps_hk_honestly_disabled(self):
        p = ROOT / "runs" / "v3" / "v3-003" / "HK" / "source_candidate_rows.json"
        if not p.is_file():
            self.skipTest("v3-003 HK source_candidate_rows.json not found")
        rows = json.loads(p.read_text())
        res = fit_risk_v4(rows, held_out="HK", class_weight="balanced")
        self.assertFalse(res["enabled"])
        self.assertEqual(res["reason"], "source_oof_gate_criteria_failed")

    def test_tta_select_v4_no_tta_guard(self):
        c1 = _Cfg(1, 5e-5, 1.0, 1.0, 0.01, True, 42)
        c2 = _Cfg(3, 5e-4, 1.0, 1.0, 0.01, True, 42)
        neg_data = [
            [{"patient_id": "p1", "gain": -0.001}, {"patient_id": "p2", "gain": -0.002}],
            [{"patient_id": "p1", "gain": -0.010}, {"patient_id": "p2", "gain": -0.008}],
        ]
        sel_neg = select_tta_config_v4([c1, c2], neg_data)
        self.assertFalse(sel_neg["source_tta_beneficial"])
        self.assertEqual(sel_neg["effective_deploy_config"]["steps"], 0)
        self.assertEqual(sel_neg["best_active_index"], 0)

        pos_data = [
            [{"patient_id": "p1", "gain": 0.005}, {"patient_id": "p2", "gain": 0.003}],
            [{"patient_id": "p1", "gain": -0.002}, {"patient_id": "p2", "gain": 0.001}],
        ]
        sel_pos = select_tta_config_v4([c1, c2], pos_data)
        self.assertTrue(sel_pos["source_tta_beneficial"])
        self.assertEqual(sel_pos["effective_deploy_config"]["steps"], 1)

    def test_locator_v4_recall_aware_selection(self):
        reports = [
            {"variant": "L0", "threshold": 0.45, "recover": False, "foreground_recall": 0.86, "mean_coverage": 0.90, "foreground_precision": 0.93},
            {"variant": "L0", "threshold": 0.25, "recover": False, "foreground_recall": 0.93, "mean_coverage": 0.92, "foreground_precision": 0.87},
            {"variant": "L0", "threshold": 0.35, "recover": False, "foreground_recall": 0.89, "mean_coverage": 0.91, "foreground_precision": 0.90},
        ]
        sel = select_locator_v4(reports, min_recall=0.90)
        self.assertTrue(sel["recall_constraint_met"])
        self.assertEqual(sel["selected"]["threshold"], 0.25)
        self.assertAlmostEqual(locator_score_v4(1.0, 1.0, 1.0), 1.0, places=6)

    def test_recover_boxes_v4_1gap_2gap_and_guards(self):
        b = (10, 10, 30, 30)
        # 1-gap recovered
        boxes, st = recover_boxes_v4([b, None, b], [0.8, 0.4, 0.8], [b, b, b])
        self.assertEqual(boxes, [b, b, b])
        self.assertEqual(st[1], "recovered_uncertain_1gap")
        # 2-gap recovered when neighbors agree strongly and weak evidence exists on BOTH
        boxes2, st2 = recover_boxes_v4([b, None, None, b], [0.8, 0.4, 0.35, 0.8], [b, b, b, b])
        self.assertEqual(boxes2, [b, b, b, b])
        self.assertEqual(st2[1:3], ["recovered_uncertain_2gap", "recovered_uncertain_2gap"])
        # 2-gap rejected when second slice lacks weak evidence
        boxes3, _ = recover_boxes_v4([b, None, None, b], [0.8, 0.4, 0.35, 0.8], [b, b, None, b])
        self.assertEqual(boxes3, [b, None, None, b])
        # Edge / confident background rejected
        boxes4, _ = recover_boxes_v4([None, b, None, b, None], [0.9, 0.9, 0.05, 0.9, 0.9], [b, b, b, b, b])
        self.assertEqual(boxes4, [None, b, None, b, None])

    def test_site_oof_splits_and_adapter_v4_selection(self):
        recs = [
            {"patient_id": "A1", "site": "HK"},
            {"patient_id": "A2", "site": "HK"},
            {"patient_id": "B1", "site": "BMC"},
            {"patient_id": "C1", "site": "UCL"},
        ]
        folds = build_site_oof_splits(recs)
        self.assertEqual(len(folds), 3)
        for held, tr, va in folds:
            self.assertTrue(all(r["site"] != held for r in tr))
            self.assertTrue(all(r["site"] == held for r in va))
            self.assertFalse({r["patient_id"] for r in tr} & {r["patient_id"] for r in va})

        rng = np.random.default_rng(7)
        b_oof = sample_prompt_v4("predicted_oof", (10, 10, 50, 50), (12, 12, 48, 48), (100, 100), rng, perturb_bounding_box)
        self.assertEqual(b_oof, (12, 12, 48, 48))
        b_fb = sample_prompt_v4("predicted_oof", (10, 10, 50, 50), None, (100, 100), rng, perturb_bounding_box)
        self.assertEqual(len(b_fb), 4)

        sel = select_adapter_v4({
            "predicted_oof": {"patient_dice_clean": 0.865, "patient_dice_shifted": 0.720},
            "mix_robust": {"patient_dice_clean": 0.860, "patient_dice_shifted": 0.815},
        })
        self.assertEqual(sel["selected_mode"], "mix_robust")

    def test_cv2_preprocess_and_identity_separation(self):
        rng = np.random.default_rng(0)
        sl = rng.normal(100.0, 20.0, size=(384, 384)).astype(np.float32)
        arr = preprocess_slice_cv2(sl, target_size=1024)
        self.assertEqual(arr.shape, (3, 1024, 1024))
        self.assertEqual(arr.dtype, np.float32)
        self.assertTrue(np.isfinite(arr).all())
        self.assertGreaterEqual(float(arr.min()), 0.0)
        self.assertLessEqual(float(arr.max()), 1.0)

        id_cv2 = make_embedding_identity_v4(
            {"fold": "BMC"}, image_sha256="abc", patient_id="p1", site="HK", slice_idx=0, shape=(384, 384, 20),
            preprocess_tag="cv2_inter_cubic_p0.5-99.5_uint8_1024_fp16",
        )
        id_sk = make_embedding_identity_v4(
            {"fold": "BMC"}, image_sha256="abc", patient_id="p1", site="HK", slice_idx=0, shape=(384, 384, 20),
            preprocess_tag="skimage_bicubic_p0.5-99.5_uint8_1024_fp16",
        )
        self.assertNotEqual(id_cv2, id_sk)
        with self.assertRaises(ValueError):
            make_embedding_identity_v4(
                {"fold": "BMC"}, image_sha256="abc", patient_id="p1", site="HK", slice_idx=0, shape=(384, 384, 20),
                preprocess_tag="unknown_tag",
            )

        st_roll = estimate_storage_gib(3887, shared_or_cleaned=True)
        st_all = estimate_storage_gib(3887, shared_or_cleaned=False, n_folds=6)
        self.assertAlmostEqual(st_roll["per_fold_cache_gib"], 7.59, places=1)
        self.assertAlmostEqual(st_all["peak_cache_gib"], 45.55, places=1)


if __name__ == "__main__":
    unittest.main()
