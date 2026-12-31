"""Phase 1 Correction Script: Apply scientifically justified header synchronization.

Preserves all original raw files in ``prostate_raw_dir`` untouched and creates a
separate validated dataset under ``prostate_corrected_dir``:
- 85 already-valid pairs are symlinked directly.
- BMC Case06 (32-bit float precision diff 2.29e-5 mm) and RUNMC Case00..Case29
  (identical voxel grid, spacing, rotation, LPS orientation, but systematic
  [0.6, 0.6, 0.5] / [0.75, 0.75, 0.5] voxel header-origin metadata offset) have
  their mask header affine synchronized to the image affine without resampling,
  preserving exact voxel-to-voxel anatomical alignment.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths


def correct_prostate_dataset() -> None:
    paths = get_paths()
    raw_root = paths.prostate_raw_dir
    corr_root = paths.prostate_corrected_dir
    corr_root.mkdir(parents=True, exist_ok=True)

    report_rows: List[Dict[str, Any]] = []

    for site_dir in sorted(raw_root.iterdir()):
        if not site_dir.is_dir():
            continue
        out_site = corr_root / site_dir.name
        out_site.mkdir(parents=True, exist_ok=True)

        files_ci = {p.name.lower(): p for p in site_dir.glob("*.nii.gz")}
        images = sorted(
            p for p in files_ci.values() if "segmentation" not in p.name.lower()
        )
        for img_path in images:
            case_id = img_path.name[:-7]
            mask_path = files_ci.get((case_id + "_segmentation.nii.gz").lower())
            if mask_path is None:
                continue

            img = nib.load(str(img_path))
            seg = nib.load(str(mask_path))

            out_img = out_site / img_path.name
            out_mask = out_site / mask_path.name
            if out_img.exists() or out_img.is_symlink():
                out_img.unlink()
            os.symlink(img_path, out_img)

            affine_ok = bool(np.allclose(img.affine, seg.affine))
            rot_diff = float(np.max(np.abs(img.affine[:3, :3] - seg.affine[:3, :3])))
            trans_diff = float(np.max(np.abs(img.affine[:3, 3] - seg.affine[:3, 3])))
            img_ax = "".join(nib.aff2axcodes(img.affine))
            seg_ax = "".join(nib.aff2axcodes(seg.affine))

            if affine_ok:
                if out_mask.exists() or out_mask.is_symlink():
                    out_mask.unlink()
                os.symlink(mask_path, out_mask)
                issue = "None"
                correction = "Unchanged (symlinked)"
                status = "VALID_ORIGINAL"
            elif (
                img.shape == seg.shape
                and img_ax == seg_ax
                and rot_diff < 1e-4
                and trans_diff < 3.0
            ):
                # Scientifically justified metadata synchronization (no resampling):
                # identical shape, rotation, voxel spacing, and LPS orientation;
                # only float32 precision (BMC Case06) or sub-voxel origin artifact (RUNMC).
                seg_arr = np.rint(seg.get_fdata(dtype=np.float32)).astype(np.uint8)
                new_seg = nib.Nifti1Image(seg_arr, img.affine.copy())
                new_seg.set_qform(img.affine.copy(), code=1)
                new_seg.set_sform(img.affine.copy(), code=0)
                if out_mask.exists() or out_mask.is_symlink():
                    out_mask.unlink()
                nib.save(new_seg, str(out_mask))

                if site_dir.name == "BMC":
                    issue = f"Float32 header rounding (max_diff={trans_diff:.2e} mm)"
                else:
                    vox_shift = np.round(
                        np.linalg.solve(img.affine[:3, :3], img.affine[:3, 3] - seg.affine[:3, 3]),
                        4,
                    ).tolist()
                    issue = f"Sub-voxel mask origin metadata offset (vox_shift={vox_shift}, max_diff={trans_diff:.3f} mm)"
                correction = "Synchronized mask qform/affine to image header (voxel grid preserved without resampling)"
                status = "CORRECTED_VALID"
            else:
                issue = f"Ambiguous spatial mismatch (rot_diff={rot_diff:.3e}, trans_diff={trans_diff:.3f}, ax={img_ax}/{seg_ax})"
                correction = "Quarantined (not included)"
                status = "QUARANTINED"

            report_rows.append(
                {
                    "site": site_dir.name,
                    "case_id": case_id,
                    "shape": str(img.shape),
                    "axcodes": f"{img_ax}/{seg_ax}",
                    "rot_max_diff": round(rot_diff, 8),
                    "trans_max_diff_mm": round(trans_diff, 6),
                    "diagnosed_issue": issue,
                    "correction_method": correction,
                    "validation_status": status,
                }
            )

    csv_out = paths.results_dir / "prostate_diagnosis" / "validation_correction_report.csv"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)

    counts: Dict[str, int] = {}
    for r in report_rows:
        counts[r["validation_status"]] = counts.get(r["validation_status"], 0) + 1
    print("Correction summary:", counts)
    print("Report CSV:", csv_out)
    print("Corrected dir:", corr_root)


if __name__ == "__main__":
    correct_prostate_dataset()
