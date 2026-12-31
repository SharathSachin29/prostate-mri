"""Unit tests for SAFE-MedSAM V2 calibration, catastrophe guards (B7), risk gate (B8),
and separated candidate/final evaluation metrics.
"""

from __future__ import annotations

import copy
import csv
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from src.evaluation.metrics_v2 import (
    compute_binary_auroc_auprc,
    compute_gate_evaluation_summary,
    patient_clustered_bootstrap_correlation,
)
from src.safety.gate_v2 import (
    CatastropheGuardGate,
    CatastropheThresholds,
    RiskAwareSafetyGateV2,
    RiskModelV2Config,
    assert_target_excluded,
    build_calibration_coverage_metadata,
    calibrate_v1_thresholds_balanced,
    compute_balanced_sample_weights,
    compute_safety_indicators_v2,
    weighted_quantile,
)


class _DummyEngine:
    def __init__(self, init_val: float = 1.0) -> None:
        self.param = torch.tensor([init_val, init_val * 2.0], dtype=torch.float32)
        self.opt_state = {"step": 0}

    def snapshot(self):
        return {
            "adapter": OrderedDict([("w", self.param.clone())]),
            "optimizer": copy.deepcopy(self.opt_state),
        }

    def mutate(self, new_val: float = 9.0) -> None:
        self.param = torch.tensor([new_val, new_val * 2.0], dtype=torch.float32)
        self.opt_state = {"step": 3}

    def restore_state(self, snapshot) -> None:
        self.param = snapshot["adapter"]["w"].clone()
        self.opt_state = copy.deepcopy(snapshot["optimizer"])


class TestSafetyGateV2(unittest.TestCase):
    def _make_source_records(self):
        recs = []
        # Deliberately imbalanced slice counts across 5 sites and 15 patients
        site_pats = {
            "BIDMC": [("BIDMC_Case06", 29), ("BIDMC_Case08", 16)],
            "BMC": [("BMC_Case03", 15), ("BMC_Case09", 10), ("BMC_Case10", 13), ("BMC_Case15", 10)],
            "I2CVB": [("I2CVB_Case00", 31), ("I2CVB_Case03", 21), ("I2CVB_Case09", 32)],
            "RUNMC": [("RUNMC_Case00", 14), ("RUNMC_Case06", 9), ("RUNMC_Case16", 20), ("RUNMC_Case18", 17)],
            "UCL": [("UCL_Case29", 16), ("UCL_Case31", 17)],
        }
        for site, pats in site_pats.items():
            for pid, n_sl in pats:
                for z in range(n_sl):
                    recs.append({"site": site, "patient_id": pid, "slice_idx": z})
        return recs

    def test_balanced_weights_equalize_sites_and_patients(self) -> None:
        recs = self._make_source_records()
        w = compute_balanced_sample_weights(recs)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=10)
        for site in ("BIDMC", "BMC", "I2CVB", "RUNMC", "UCL"):
            site_w = sum(wi for r, wi in zip(recs, w) if r["site"] == site)
            self.assertAlmostEqual(site_w, 0.2, places=10)
        # All 4 BMC patients have equal weight (0.2 / 4 = 0.05) despite 10 vs 15 slices
        for pid in ("BMC_Case03", "BMC_Case09", "BMC_Case10", "BMC_Case15"):
            pw = sum(wi for r, wi in zip(recs, w) if r["patient_id"] == pid)
            self.assertAlmostEqual(pw, 0.05, places=10)

    def test_target_exclusion_raises_on_hk_leak(self) -> None:
        recs = self._make_source_records()
        assert_target_excluded(recs, "HK")  # passes cleanly
        leaked = list(recs) + [{"site": "HK", "patient_id": "HK_Case38", "slice_idx": 5}]
        with self.assertRaises(AssertionError):
            assert_target_excluded(leaked, "HK")
        leaked_pid = list(recs) + [{"site": "OTHER", "patient_id": "HK_Case99", "slice_idx": 1}]
        with self.assertRaises(AssertionError):
            assert_target_excluded(leaked_pid, "HK")

    def test_real_hk_source_val_manifest_coverage(self) -> None:
        val_csv = Path(__file__).resolve().parent.parent / "data" / "splits" / "prostate" / "lovo_HK" / "source_val_slices.csv"
        if not val_csv.is_file():
            self.skipTest("lovo_HK manifest not present")
        with val_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        meta = build_calibration_coverage_metadata(rows, "HK", "source_predicted", "test")
        self.assertEqual(meta["n_slices"], 270)
        self.assertEqual(meta["n_patients"], 15)
        self.assertEqual(meta["n_sites"], 5)
        self.assertNotIn("HK", meta["site_slice_counts"])

    def test_weighted_quantile_reproducibility(self) -> None:
        vals = [0.1, 0.2, 0.5, 0.9]
        wts = [0.25, 0.25, 0.25, 0.25]
        q1 = weighted_quantile(vals, wts, 0.5)
        q2 = weighted_quantile(vals, wts, 0.5)
        self.assertEqual(q1, q2)
        self.assertAlmostEqual(q1, 0.35, places=6)

    def test_catastrophe_guard_empty_mask_context(self) -> None:
        gate = CatastropheGuardGate(CatastropheThresholds())
        zeros = np.zeros((16, 16), dtype=np.float32)
        ones_box = np.zeros((16, 16), dtype=np.float32)
        ones_box[4:12, 4:12] = 0.9

        # Legitimate empty -> empty MUST pass (not classified as failure!)
        ind_empty_ok = compute_safety_indicators_v2(
            zeros, zeros, 0.0, 0.0, 0.0, 0.0, 0.1, is_finite=True
        )
        self.assertEqual(gate.check_indicators(ind_empty_ok), [])

        # Non-empty -> empty MUST trigger catastrophic_empty_collapse
        ind_collapse = compute_safety_indicators_v2(
            ones_box, zeros, 0.01, 0.0, 0.0, 0.0, 0.1, is_finite=True
        )
        self.assertIn("catastrophic_empty_collapse", gate.check_indicators(ind_collapse))

    def test_catastrophe_guard_non_finite_and_invalid_params(self) -> None:
        gate = CatastropheGuardGate(CatastropheThresholds())
        base = np.full((8, 8), 0.7, dtype=np.float32)
        ind_bad = compute_safety_indicators_v2(
            base, base, 0.1, float("nan"), 0.0, 0.0, 0.1,
            is_finite=False, losses_finite=False, has_invalid_adapter_params=True,
        )
        rs = gate.check_indicators(ind_bad)
        self.assertIn("non_finite_output", rs)
        self.assertIn("non_finite_loss", rs)
        self.assertIn("invalid_adapter_params", rs)

    def test_exact_rollback_and_episodic_isolation_v2(self) -> None:
        cfg = RiskModelV2Config(
            feature_names=["entropy_delta"],
            means=[0.0],
            stds=[1.0],
            weights=[1.0],
            intercept=0.0,
            risk_threshold=0.0,
        )
        gate = RiskAwareSafetyGateV2(cfg)
        eng = _DummyEngine(init_val=3.5)
        pre_snap = eng.snapshot()
        eng.mutate(new_val=99.0)

        arr = np.zeros((10, 10), dtype=np.float32)
        arr[2:6, 2:6] = 0.8
        ind_risky = compute_safety_indicators_v2(
            arr, arr, 0.01, 0.05, 0.0, 0.0, 0.1, is_finite=True
        )  # entropy_delta = +0.04 > 0 -> rejected!
        tta_res = {
            "pre_snapshot": pre_snap,
            "pre_probs": arr,
            "post_probs": arr * 0.5,
            "pre_mask": (arr > 0.5).astype(np.uint8),
            "post_mask": (arr > 0.9).astype(np.uint8),
        }
        out = gate.apply(eng, tta_res, ind_risky)
        self.assertFalse(out["decision"].accepted)
        self.assertTrue(out["decision"].rolled_back)
        self.assertTrue(torch.equal(eng.param, pre_snap["adapter"]["w"]))
        self.assertEqual(eng.opt_state["step"], 0)
        self.assertTrue(np.array_equal(out["final_mask"], tta_res["pre_mask"]))

    def test_auroc_direction_and_single_class_none(self) -> None:
        good = compute_binary_auroc_auprc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
        self.assertAlmostEqual(good["auroc"], 1.0, places=6)
        self.assertAlmostEqual(good["auprc"], 1.0, places=6)

        inv = compute_binary_auroc_auprc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1])
        self.assertAlmostEqual(inv["auroc"], 0.0, places=6)

        single = compute_binary_auroc_auprc([0.1, 0.2, 0.3], [0, 0, 0])
        self.assertIsNone(single["auroc"])
        self.assertIsNone(single["auprc"])

    def test_separated_candidate_vs_final_denominators(self) -> None:
        # 2 patients: P1 has 1 slice (rejected, cand harmed), P2 has 3 slices (2 accepted, 1 rejected)
        records = [
            {"patient_id": "P1", "has_gt": True, "pre_dice": 0.80, "cand_dice": 0.70, "final_dice": 0.80, "cand_risk_score": 0.9, "accepted": False, "rolled_back": True},
            {"patient_id": "P2", "has_gt": True, "pre_dice": 0.80, "cand_dice": 0.85, "final_dice": 0.85, "cand_risk_score": 0.1, "accepted": True, "rolled_back": False},
            {"patient_id": "P2", "has_gt": True, "pre_dice": 0.80, "cand_dice": 0.78, "final_dice": 0.78, "cand_risk_score": 0.4, "accepted": True, "rolled_back": False},
            {"patient_id": "P2", "has_gt": True, "pre_dice": 0.80, "cand_dice": 0.82, "final_dice": 0.80, "cand_risk_score": 0.7, "accepted": False, "rolled_back": True},
        ]
        summary = compute_gate_evaluation_summary(records, harm_threshold=0.005)
        self.assertAlmostEqual(summary["rollback_rate_micro"], 2 / 4, places=4)
        # Macro: (1.0 + 1/3) / 2 = 2/3
        self.assertAlmostEqual(summary["rollback_rate_macro_patient"], 2 / 3, places=4)
        # Candidate harm detection (<0): risks [0.9, 0.4] for harmed vs [0.1, 0.7] for helped -> 3/4 pairs right = 0.75
        self.assertAlmostEqual(summary["candidate_harm_detection_lt_0"]["auroc"], 0.75, places=4)
        # Final slice negative transfer (<0): only 1 of 4 harmed after rollback
        self.assertAlmostEqual(summary["slice_final_neg_transfer_lt_0"], 0.25, places=4)
        # Candidate slice negative transfer (<0): 2 of 4 harmed before rollback
        self.assertAlmostEqual(summary["slice_cand_neg_transfer_lt_0"], 0.50, places=4)
        self.assertAlmostEqual(summary["false_accept_harm_rate_any"], 0.50, places=4)
        self.assertAlmostEqual(summary["false_reject_beneficial_rate_any"], 0.50, places=4)

    def test_patient_clustered_bootstrap_corr(self) -> None:
        pids = ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"]
        x = [1, 2, 3, 4, 5, 6, 7, 8]
        y = [2, 4, 6, 8, 10, 12, 14, 16]
        res = patient_clustered_bootstrap_correlation(pids, x, y, n_boot=200, seed=42)
        self.assertEqual(res["n_patients"], 4)
        self.assertAlmostEqual(res["pearson_r"], 1.0, places=4)
        self.assertAlmostEqual(res["spearman_rho"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
