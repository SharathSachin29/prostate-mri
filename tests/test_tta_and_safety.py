"""Phase 5 verification tests: label-free TTA, safety indicators, gate, and rollback."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.adaptation import (
    EpisodicTTAAdapter,
    TTAConfig,
    binary_entropy_loss,
    generate_label_free_perturbed_boxes,
    prompt_consistency_loss,
)
from src.models import (
    SafeMedSAMModel,
    load_medsam_model,
    preprocess_image_for_medsam,
    scale_box_to_1024,
)
from src.safety import (
    SafetyGate,
    SafetyIndicators,
    SafetyThresholds,
    calibrate_thresholds_from_source_val,
    compute_safety_indicators,
)


class TestTTAAndSafetyGate(unittest.TestCase):
    """Tests for Phase 5 label-free TTA and safety-aware rollback."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cls.medsam = load_medsam_model(device=cls.device, freeze_all=True)

    def test_entropy_and_consistency_losses(self) -> None:
        zero_logits = torch.zeros(1, 1, 16, 16)
        ent = binary_entropy_loss(zero_logits)
        self.assertAlmostEqual(float(ent.item()), float(np.log(2.0)), places=5)

        p = torch.full((1, 1, 8, 8), 0.7)
        self.assertAlmostEqual(float(prompt_consistency_loss(p, [p]).item()), 0.0, places=6)

        boxes = generate_label_free_perturbed_boxes([100, 100, 400, 400], num_perturbations=3)
        self.assertEqual(len(boxes), 3)

    def test_episodic_tta_safety_accept_and_exact_rollback(self) -> None:
        paths = get_paths()
        img_np = np.array(Image.open(paths.project_root / "data" / "demo" / "img_demo.png"))
        img_1024, (h, w) = preprocess_image_for_medsam(img_np, cast_uint8=True)
        box_1024 = scale_box_to_1024([95, 255, 190, 350], h, w).squeeze(0).tolist()

        safe_model = SafeMedSAMModel(self.medsam, bottleneck_dim=64)
        with torch.no_grad():
            emb = safe_model.encode_image(img_1024.to(self.device))

        frozen_ref = {
            k: v.detach().cpu().clone()
            for k, v in list(safe_model.medsam.mask_decoder.state_dict().items())[:4]
        }

        tta = EpisodicTTAAdapter(
            safe_model,
            TTAConfig(num_steps=3, lr=5e-4, episodic=True, seed=42),
        )
        source_snap = safe_model.snapshot_adapter_state()

        # Run episodic TTA (strictly label-free)
        out = tta.adapt_case(emb, box_1024, output_size=(h, w), case_seed=101)
        self.assertTrue(out["is_finite"])
        self.assertEqual(len(out["loss_history"]), 3)
        self.assertGreater(out["adapter_l2_drift"], 0.0)

        # Frozen weights untouched
        for k, v0 in frozen_ref.items():
            v1 = safe_model.medsam.mask_decoder.state_dict()[k].detach().cpu()
            self.assertTrue(torch.equal(v0, v1))

        # 1. Permissive safety gate -> accepts
        permissive_gate = SafetyGate(
            SafetyThresholds(
                min_fg_ratio=1e-4,
                max_fg_ratio=0.8,
                max_relative_fg_change=0.9,
                min_pre_post_dice=0.1,
                max_prompt_consistency_l2=0.5,
                max_adapter_drift=50.0,
                max_post_entropy=0.7,
            )
        )
        acc = permissive_gate.apply(tta, out)
        self.assertTrue(acc["decision"].accepted)
        self.assertFalse(acc["decision"].rolled_back)
        self.assertTrue(np.array_equal(acc["final_mask"], out["post_mask"]))

        # 2. Strict safety gate -> forces rejection & exact rollback to pre_snapshot
        strict_gate = SafetyGate(SafetyThresholds(max_adapter_drift=1e-9))
        rej = strict_gate.apply(tta, out)
        self.assertFalse(rej["decision"].accepted)
        self.assertTrue(rej["decision"].rolled_back)
        self.assertIn("excessive_adapter_parameter_drift", rej["decision"].reasons)
        self.assertTrue(np.array_equal(rej["final_mask"], out["pre_mask"]))

        for k, v0 in source_snap.items():
            v_after_rb = safe_model.adapter.state_dict()[k].detach().cpu()
            self.assertTrue(torch.equal(v0, v_after_rb), f"Exact rollback failed on {k}")

        # 3. Calibration helper from source-validation indicators
        ind = compute_safety_indicators(
            out["pre_probs"],
            out["post_probs"],
            out["pre_entropy"],
            out["post_entropy"],
            out["post_prompt_consistency_l2"],
            out["adapter_l2_drift"],
            out["is_finite"],
        )
        cal = calibrate_thresholds_from_source_val([ind], quantile=0.95)
        self.assertIsInstance(cal, SafetyThresholds)


if __name__ == "__main__":
    unittest.main(verbosity=2)
