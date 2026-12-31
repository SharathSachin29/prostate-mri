"""Automated environment and reusable MedSAM loader verification tests."""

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
from src.models import (
    EXPECTED_MEDSAM_VIT_B_SIZE,
    count_parameters,
    load_medsam_model,
    predict_medsam_mask,
)


class TestEnvironmentAndMedSAMLoader(unittest.TestCase):
    """Verify CUDA environment, checkpoint integrity, and reusable MedSAM loading."""

    def test_paths_and_checkpoint_exist(self) -> None:
        paths = get_paths()
        self.assertTrue(paths.project_root.is_dir())
        self.assertTrue(paths.medsam_repo.is_dir())
        self.assertTrue(paths.medsam_checkpoint.is_file())
        self.assertEqual(
            paths.medsam_checkpoint.stat().st_size, EXPECTED_MEDSAM_VIT_B_SIZE
        )

    def test_cuda_available_and_matmul(self) -> None:
        self.assertTrue(torch.cuda.is_available(), "CUDA GPU is required for WSL execution")
        a = torch.randn((64, 64), device="cuda:0")
        b = torch.randn((64, 64), device="cuda:0")
        c = a @ b
        self.assertEqual(c.shape, (64, 64))
        self.assertTrue(torch.isfinite(c).all().item())

    def test_reusable_medsam_load_and_demo_inference(self) -> None:
        paths = get_paths()
        demo_img_path = paths.project_root / "data" / "demo" / "img_demo.png"
        self.assertTrue(demo_img_path.is_file())

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        model = load_medsam_model(freeze_all=True)
        stats = count_parameters(model)
        self.assertGreater(stats["total"], 90_000_000)
        self.assertEqual(stats["trainable"], 0)
        self.assertEqual(stats["frozen"], stats["total"])

        img = np.array(Image.open(demo_img_path))
        result = predict_medsam_mask(
            model, img, box=[95, 255, 190, 350], cast_uint8=True
        )

        mask = result["mask"]
        self.assertEqual(mask.shape, img.shape[:2])
        fg_pixels = int((mask > 0).sum())
        self.assertEqual(fg_pixels, 4888)

        ref_seg_path = (
            paths.medsam_repo / "results" / "demo" / "seg_img_demo.png"
        )
        if ref_seg_path.is_file():
            ref_seg = np.array(Image.open(ref_seg_path))
            self.assertTrue(np.array_equal(mask, (ref_seg > 0).astype(np.uint8)))

        self.assertEqual(tuple(result["image_embedding"].shape), (1, 256, 64, 64))
        self.assertEqual(tuple(result["low_res_logits"].shape), (1, 1, 256, 256))

        peak_mb = (
            torch.cuda.max_memory_allocated() / (1024**2)
            if torch.cuda.is_available()
            else 0.0
        )
        print(
            f"\n[MedSAM Loader Test] total_params={stats['total']:,}, "
            f"fg_pixels={fg_pixels}, peak_vram_mb={peak_mb:.1f}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
