"""FastAPI backend endpoint smoke and integration tests."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app


class TestBackendAPI(unittest.TestCase):
    """Verify FastAPI endpoints, upload validation, and MedSAM GPU execution."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_system_models_datasets(self) -> None:
        h = self.client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        s = self.client.get("/api/system")
        self.assertEqual(s.status_code, 200)
        self.assertIn("active_workspace", s.json())

        m = self.client.get("/api/models")
        self.assertEqual(m.status_code, 200)
        ids = {entry["id"] for entry in m.json()["models"]}
        self.assertTrue({"B0", "B1", "B2", "B3", "B4", "B5", "nnunet"}.issubset(ids))

        d = self.client.get("/api/datasets")
        self.assertEqual(d.status_code, 200)
        self.assertGreaterEqual(len(d.json()["datasets"]), 3)

    def test_demo_image_and_nifti_upload_and_security(self) -> None:
        meta = self.client.get("/api/images/demo/metadata")
        self.assertEqual(meta.status_code, 200)
        self.assertTrue(meta.json()["is_demo"])

        sl = self.client.get("/api/images/demo/slice?phase_idx=0&slice_idx=0")
        self.assertEqual(sl.status_code, 200)
        self.assertGreater(len(sl.json()["image_base64_png"]), 100)

        # Path traversal attempt must fail
        bad = self.client.get("/api/images/..%2F..%2Fetc%2Fpasswd/metadata")
        self.assertIn(bad.status_code, (400, 404))

        # Unsupported extension must fail
        bad_up = self.client.post(
            "/api/images/upload",
            files={"file": ("malware.exe", b"MZ1234", "application/octet-stream")},
        )
        self.assertEqual(bad_up.status_code, 400)

        # Valid synthetic NIfTI upload
        vol = np.random.default_rng(1).uniform(0, 200, size=(32, 32, 3, 2)).astype(np.float32)
        buf = io.BytesIO()
        nib.Nifti1Image(vol, np.diag([1.5, 1.5, 8.0, 1.0])).to_file_map(
            {"image": nib.FileHolder(fileobj=buf)}
        )
        # Save via nibabel to temp file bytes cleanly
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".nii.gz") as tmp:
            nib.save(nib.Nifti1Image(vol, np.diag([1.5, 1.5, 8.0, 1.0])), tmp.name)
            nii_bytes = Path(tmp.name).read_bytes()

        up = self.client.post(
            "/api/images/upload",
            files={"file": ("../../test_cardiac.nii.gz", nii_bytes, "application/gzip")},
        )
        self.assertEqual(up.status_code, 200)
        up_json = up.json()
        self.assertTrue(up_json["is_nifti"])
        self.assertEqual(up_json["num_slices"], 3)
        self.assertEqual(up_json["num_phases"], 2)

        sl_up = self.client.get(f"/api/images/{up_json['image_id']}/slice?phase_idx=1&slice_idx=2")
        self.assertEqual(sl_up.status_code, 200)

    def test_segmentation_tta_safety_and_metrics(self) -> None:
        resp = self.client.post(
            "/api/segment",
            json={
                "image_id": "demo",
                "box": [95, 255, 190, 350],
                "phase_idx": 0,
                "slice_idx": 0,
                "method": "B5",
                "structure": "CUSTOM",
                "tta_steps": 2,
                "tta_lr": 0.0005,
                "lambda_entropy": 1.0,
                "lambda_consistency": 1.0,
                "episodic": True,
                "allow_demo_adapter": True,
            },
        )
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        data = resp.json()
        self.assertTrue(data["is_demonstration"])
        self.assertEqual(data["demonstration_label"], "DEMONSTRATION ONLY — NOT A REAL MODEL RESULT")
        self.assertIsNotNone(data["b0_mask_base64_png"])
        self.assertIsNotNone(data["final_mask_base64_png"])
        self.assertEqual(len(data["loss_history"]), 2)

        ev = self.client.get("/api/safety/events")
        self.assertEqual(ev.status_code, 200)
        self.assertGreaterEqual(len(ev.json()), 1)

        exps = self.client.get("/api/experiments")
        self.assertEqual(exps.status_code, 200)
        self.assertGreaterEqual(len(exps.json()), 1)

        met = self.client.get("/api/metrics")
        self.assertEqual(met.status_code, 200)
        self.assertIn("note", met.json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
