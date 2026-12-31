"""Phase 1 & 2 verification tests: residual adapter, gradients, rollback, and trainer smoke test."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.models import (
    ResidualBottleneckAdapter,
    SafeMedSAMModel,
    SourceAdapterTrainer,
    TrainConfig,
    load_medsam_model,
    preprocess_image_for_medsam,
    scale_box_to_1024,
)


class _SyntheticEmbeddingDataset(Dataset):
    """Synthetic dataset strictly for engineering verification (not medical results)."""

    def __init__(self, emb: torch.Tensor, box: torch.Tensor, mask: torch.Tensor, n: int = 4) -> None:
        self.emb = emb.cpu()
        self.box = box.cpu()
        self.mask = mask.cpu()
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        return {
            "image_embedding": self.emb.clone(),
            "box_1024": self.box.clone(),
            "mask": self.mask.clone(),
        }


class _SyntheticImageDataset(Dataset):
    """Synthetic 1024x1024 image dataset to measure non-cached full-forward VRAM."""

    def __init__(self, img_1024: torch.Tensor, box: torch.Tensor, mask: torch.Tensor, n: int = 2) -> None:
        self.img = img_1024.cpu()
        self.box = box.cpu()
        self.mask = mask.cpu()
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        return {
            "image_1024": self.img.clone(),
            "box_1024": self.box.clone(),
            "mask": self.mask.clone(),
        }


class TestAdapterAndTrainer(unittest.TestCase):
    """Tests for Phase 1 adapter properties and Phase 2 training pipeline."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cls.medsam = load_medsam_model(device=cls.device, freeze_all=True)

    def test_adapter_identity_init_and_param_counts(self) -> None:
        for bdim in (32, 64):
            adapter = ResidualBottleneckAdapter(in_channels=256, bottleneck_dim=bdim).to(self.device)
            x = torch.randn(2, 256, 64, 64, device=self.device)
            y = adapter(x)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(torch.equal(y, x), f"Expected exact identity init for dim={bdim}")
            p_count = sum(p.numel() for p in adapter.parameters())
            print(f"\n[Adapter dim={bdim}] params={p_count:,}")

    def test_gradient_flow_frozen_weights_and_exact_rollback(self) -> None:
        safe_model = SafeMedSAMModel(self.medsam, bottleneck_dim=64)
        summary = safe_model.parameter_summary()
        self.assertEqual(summary["trainable"], summary["adapter_params"])
        self.assertEqual(summary["frozen"], summary["total"] - summary["adapter_params"])
        self.assertLess(summary["trainable_pct"], 0.2)

        # Reference clone of frozen MedSAM weights and initial adapter snapshot
        frozen_sample_before = {
            k: v.detach().cpu().clone()
            for k, v in list(safe_model.medsam.mask_decoder.state_dict().items())[:5]
        }
        adapter_snapshot = safe_model.snapshot_adapter_state()

        emb = torch.randn(1, 256, 64, 64, device=self.device)
        box = torch.tensor([[200.0, 200.0, 600.0, 600.0]], device=self.device)
        target = torch.zeros(1, 1, 256, 256, device=self.device)
        target[:, :, 64:160, 64:160] = 1.0

        opt = torch.optim.AdamW(safe_model.adapter.parameters(), lr=1e-2)
        safe_model.train(True)

        # Two steps so up.weight becomes non-zero in step 1 and propagates to all earlier layers in step 2
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            out = safe_model.forward_from_embeddings(emb, box, output_size=(256, 256))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], target)
            loss.backward()
            if step == 1:
                for name, p in safe_model.adapter.named_parameters():
                    self.assertIsNotNone(p.grad, f"Missing grad for {name}")
                    self.assertTrue(torch.isfinite(p.grad).all().item())
                    self.assertGreater(p.grad.abs().sum().item(), 0.0, f"Zero grad for {name}")
            opt.step()

        # Verify adapter changed
        changed = any(
            not torch.equal(v.cpu(), adapter_snapshot[k])
            for k, v in safe_model.adapter.state_dict().items()
        )
        self.assertTrue(changed, "Adapter parameters did not update after optimizer steps")

        # Verify frozen MedSAM weights remain bitwise unchanged
        for k, v_before in frozen_sample_before.items():
            v_after = safe_model.medsam.mask_decoder.state_dict()[k].detach().cpu()
            self.assertTrue(torch.equal(v_before, v_after), f"Frozen param {k} changed!")

        # Verify exact rollback
        safe_model.restore_adapter_state(adapter_snapshot)
        for k, v_orig in adapter_snapshot.items():
            v_restored = safe_model.adapter.state_dict()[k].detach().cpu()
            self.assertTrue(torch.equal(v_orig, v_restored), f"Rollback mismatch on {k}")

        print(
            f"\n[SafeMedSAM Params] total={summary['total']:,}, "
            f"adapter={summary['adapter_params']:,}, "
            f"trainable_pct={summary['trainable_pct']:.4f}%"
        )

    def test_synthetic_training_smoke_and_vram(self) -> None:
        """Engineering smoke test: cached-embedding and non-cached VRAM + resume."""
        paths = get_paths()
        img_np = np.array(Image.open(paths.project_root / "data" / "demo" / "img_demo.png"))
        img_1024, (h, w) = preprocess_image_for_medsam(img_np, cast_uint8=True)
        box_1024 = torch.from_numpy(scale_box_to_1024([95, 255, 190, 350], h, w)).squeeze(0)

        safe_model = SafeMedSAMModel(self.medsam, bottleneck_dim=64)
        with torch.no_grad():
            emb = safe_model.encode_image(img_1024.to(self.device)).squeeze(0).cpu()

        # Synthetic target box mask at 256x256 for engineering convergence check
        syn_mask = torch.zeros(1, 256, 256, dtype=torch.float32)
        syn_mask[:, 120:180, 50:110] = 1.0

        train_ds = _SyntheticEmbeddingDataset(emb, box_1024, syn_mask, n=4)
        val_ds = _SyntheticEmbeddingDataset(emb, box_1024, syn_mask, n=2)
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TrainConfig(
                epochs=3,
                lr=1e-2,
                grad_accum_steps=2,
                use_amp=True,
                patience=5,
                seed=42,
                use_cached_embeddings=True,
            )
            trainer = SourceAdapterTrainer(safe_model, cfg, output_dir=tmpdir, device=self.device)
            res = trainer.fit(train_loader, val_loader)
            self.assertEqual(res["epochs_completed"], 3)
            self.assertLess(res["history"][-1]["train_loss"], res["history"][0]["train_loss"])
            self.assertTrue((Path(tmpdir) / "adapter_best.pth").is_file())
            self.assertTrue((Path(tmpdir) / "training_history.csv").is_file())
            self.assertTrue((Path(tmpdir) / "training_history.json").is_file())

            # Test training resumption for epoch 4
            resumed_cfg = TrainConfig(
                epochs=4,
                lr=1e-2,
                grad_accum_steps=2,
                use_amp=True,
                patience=5,
                seed=42,
                use_cached_embeddings=True,
            )
            trainer2 = SourceAdapterTrainer(
                SafeMedSAMModel(self.medsam, bottleneck_dim=64),
                resumed_cfg,
                output_dir=tmpdir,
                device=self.device,
            )
            res2 = trainer2.fit(
                train_loader, val_loader, resume_from=Path(tmpdir) / "adapter_last.pth"
            )
            self.assertEqual(res2["epochs_completed"], 4)

            cached_alloc = res["history"][-1]["peak_alloc_mb"]
            cached_res = res["history"][-1]["peak_reserved_mb"]

            # Also measure non-cached image_encoder + adapter + mask_decoder training VRAM
            non_cached_ds = _SyntheticImageDataset(img_1024.squeeze(0), box_1024, syn_mask, n=2)
            non_cached_loader = DataLoader(non_cached_ds, batch_size=1, shuffle=False)
            nc_cfg = TrainConfig(
                epochs=1,
                lr=1e-3,
                grad_accum_steps=2,
                use_amp=True,
                use_cached_embeddings=False,
            )
            trainer3 = SourceAdapterTrainer(
                SafeMedSAMModel(self.medsam, bottleneck_dim=64),
                nc_cfg,
                output_dir=Path(tmpdir) / "nc",
                device=self.device,
            )
            res_nc = trainer3.fit(non_cached_loader, non_cached_loader)
            nc_alloc = res_nc["history"][0]["peak_alloc_mb"]
            nc_res = res_nc["history"][0]["peak_reserved_mb"]

            print(
                f"\n[Trainer Smoke Test] cached_vram=(alloc={cached_alloc:.1f} MiB, reserved={cached_res:.1f} MiB), "
                f"non_cached_vram=(alloc={nc_alloc:.1f} MiB, reserved={nc_res:.1f} MiB), "
                f"loss={res['history'][0]['train_loss']:.4f}->{res['history'][-1]['train_loss']:.4f}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
