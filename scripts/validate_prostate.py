"""Validate SAML multi-site prostate MRI-mask pairs (raw or corrected)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths


def validate_prostate_dir(root: Path) -> int:
    total = 0
    valid = 0
    total_slices = 0
    errors = []

    for site in sorted(root.iterdir()):
        if not site.is_dir():
            continue

        files = {p.name.lower(): p for p in site.glob("*.nii.gz")}
        images = [p for p in files.values() if "segmentation" not in p.name.lower()]

        print(f"\nSite: {site.name}", flush=True)
        print(f"Patients: {len(images)}", flush=True)

        site_valid = 0
        for image in sorted(images):
            total += 1
            mask_name = image.name[:-7] + "_segmentation.nii.gz"
            mask = files.get(mask_name.lower())
            if mask is None:
                errors.append(f"Missing mask: {image}")
                continue

            try:
                img = nib.load(str(image))
                seg = nib.load(str(mask))

                if len(img.shape) != 3:
                    errors.append(f"Not 3D: {image}")
                    continue
                if img.shape != seg.shape:
                    errors.append(f"Shape mismatch: {image}")
                    continue
                if not np.allclose(img.affine, seg.affine):
                    errors.append(f"Affine mismatch: {image}")
                    continue

                image_data = img.get_fdata(dtype=np.float32)
                mask_data = seg.get_fdata(dtype=np.float32)

                if not np.isfinite(image_data).all():
                    errors.append(f"Invalid MRI values: {image}")
                    continue
                if not np.isfinite(mask_data).all():
                    errors.append(f"Invalid mask values: {mask}")
                    continue
                if not np.any(mask_data > 0):
                    errors.append(f"Empty mask: {mask}")
                    continue

                site_valid += 1
                valid += 1
                total_slices += nib.as_closest_canonical(img).shape[2]
            except Exception as exc:
                errors.append(f"{image}: {exc}")

        print(f"Valid image-mask pairs: {site_valid}", flush=True)

    print("\n========== DATASET SUMMARY ==========")
    print(f"Total patients: {total}")
    print(f"Valid pairs: {valid}")
    print(f"Axial slices: {total_slices}")
    print(f"Errors: {len(errors)}")
    for error in errors:
        print(error)

    if total == 116 and valid == total and not errors:
        print("DATASET VALIDATION SUCCESSFUL")
        return 0
    print("DATASET REQUIRES INSPECTION")
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate prostate NIfTI image-mask pairs.")
    parser.add_argument("--root", type=str, default=None, help="Prostate dataset directory.")
    args = parser.parse_args()
    root = Path(args.root) if args.root else get_paths().prostate_raw_dir
    raise SystemExit(validate_prostate_dir(root))


if __name__ == "__main__":
    main()
