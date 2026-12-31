"""Phase 1 Diagnostic Script for SAML Multi-Site Prostate MRI Dataset.

Inspects all 116 MRI-mask pairs (with detailed analysis of the 31 affine-mismatched
cases: BMC Case06 and all 30 RUNMC patients), checks dimensions, affines, qform/sform
codes, voxel spacings, orientation, physical transforms, foreground volume, and
generates axial/sagittal/coronal visual overlays without modifying any raw files.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths


def _save_triplanar_overlay(
    img_data: np.ndarray,
    seg_data: np.ndarray,
    title: str,
    out_png: Path,
) -> None:
    """Save axial, sagittal, and coronal overlays centered on mask foreground."""
    fg_coords = np.argwhere(seg_data > 0)
    if fg_coords.size == 0:
        cx, cy, cz = [s // 2 for s in img_data.shape]
    else:
        cx, cy, cz = np.round(fg_coords.mean(axis=0)).astype(int).tolist()

    cx = int(np.clip(cx, 0, img_data.shape[0] - 1))
    cy = int(np.clip(cy, 0, img_data.shape[1] - 1))
    cz = int(np.clip(cz, 0, img_data.shape[2] - 1))

    # Normalize image to [0, 1] using 1st-99th percentiles
    lo, hi = np.percentile(img_data, [1, 99])
    norm = np.clip((img_data - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)

    views = [
        ("Axial (Z={})".format(cz), norm[:, :, cz].T, seg_data[:, :, cz].T),
        ("Sagittal (X={})".format(cx), norm[cx, :, :].T, seg_data[cx, :, :].T),
        ("Coronal (Y={})".format(cy), norm[:, cy, :].T, seg_data[:, cy, :].T),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (vname, sl_img, sl_seg) in zip(axes, views):
        ax.imshow(sl_img, cmap="gray", origin="lower")
        mask_overlay = np.ma.masked_where(sl_seg <= 0, sl_seg)
        ax.imshow(mask_overlay, cmap="autumn", alpha=0.45, origin="lower", interpolation="nearest")
        ax.set_title(vname, fontsize=10)
        ax.axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def diagnose_all() -> None:
    paths = get_paths()
    raw_root = paths.prostate_raw_dir
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Prostate raw directory not found: {raw_root}")

    diag_dir = paths.results_dir / "prostate_diagnosis"
    overlays_dir = diag_dir / "overlays"
    diag_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    affected_details: List[Dict[str, Any]] = []

    for site_dir in sorted(raw_root.iterdir()):
        if not site_dir.is_dir():
            continue
        files_ci = {p.name.lower(): p for p in site_dir.glob("*.nii.gz")}
        images = sorted(
            p for p in files_ci.values() if "segmentation" not in p.name.lower()
        )
        for img_path in images:
            case_id = img_path.name[:-7]
            mask_path = files_ci.get((case_id + "_segmentation.nii.gz").lower())
            if mask_path is None:
                rows.append({"site": site_dir.name, "case_id": case_id, "status": "MISSING_MASK"})
                continue

            img = nib.load(str(img_path))
            seg = nib.load(str(mask_path))

            img_zooms = tuple(round(float(z), 6) for z in img.header.get_zooms()[:3])
            seg_zooms = tuple(round(float(z), 6) for z in seg.header.get_zooms()[:3])
            img_ax = "".join(nib.aff2axcodes(img.affine))
            seg_ax = "".join(nib.aff2axcodes(seg.affine))

            img_q, img_qcode = img.get_qform(coded=True)
            img_s, img_scode = img.get_sform(coded=True)
            seg_q, seg_qcode = seg.get_qform(coded=True)
            seg_s, seg_scode = seg.get_sform(coded=True)

            affine_max_diff = float(np.max(np.abs(img.affine - seg.affine)))
            rot_max_diff = float(np.max(np.abs(img.affine[:3, :3] - seg.affine[:3, :3])))
            trans_max_diff = float(np.max(np.abs(img.affine[:3, 3] - seg.affine[:3, 3])))
            affine_allclose = bool(np.allclose(img.affine, seg.affine))

            img_data = img.get_fdata(dtype=np.float32)
            seg_data = seg.get_fdata(dtype=np.float32)
            unique_labels = sorted(np.unique(np.rint(seg_data)).astype(int).tolist())
            fg_voxels = int(np.sum(seg_data > 0))
            voxel_vol_mm3 = float(np.prod(img_zooms))
            fg_vol_ml = (fg_voxels * voxel_vol_mm3) / 1000.0

            # Check canonical RAS+ alignment
            img_can = nib.as_closest_canonical(img)
            seg_can = nib.as_closest_canonical(seg)
            can_affine_diff = float(np.max(np.abs(img_can.affine - seg_can.affine)))

            # Check voxel-wise vs flipped overlay intensity / center-of-mass sanity
            fg_pts = np.argwhere(seg_data > 0)
            com_vox = (
                [round(float(x), 2) for x in fg_pts.mean(axis=0)]
                if fg_pts.size > 0
                else [0.0, 0.0, 0.0]
            )
            rel_com = [
                round(com_vox[i] / max(1, img.shape[i]), 3) for i in range(3)
            ]

            row = {
                "site": site_dir.name,
                "case_id": case_id,
                "image_file": img_path.name,
                "mask_file": mask_path.name,
                "img_shape": str(img.shape),
                "seg_shape": str(seg.shape),
                "shape_match": img.shape == seg.shape,
                "img_spacing": str(img_zooms),
                "seg_spacing": str(seg_zooms),
                "spacing_match": bool(np.allclose(img_zooms, seg_zooms, atol=1e-4)),
                "img_axcodes": img_ax,
                "seg_axcodes": seg_ax,
                "img_qcode": int(img_qcode),
                "img_scode": int(img_scode),
                "seg_qcode": int(seg_qcode),
                "seg_scode": int(seg_scode),
                "affine_allclose_default": affine_allclose,
                "affine_max_diff": affine_max_diff,
                "rot_max_diff": rot_max_diff,
                "trans_max_diff": trans_max_diff,
                "canonical_affine_diff": can_affine_diff,
                "unique_labels": str(unique_labels),
                "fg_voxels": fg_voxels,
                "fg_vol_ml": round(fg_vol_ml, 2),
                "mask_com_rel_xyz": str(rel_com),
            }
            rows.append(row)

            if not affine_allclose or img.shape != seg.shape:
                detail = {
                    **row,
                    "img_affine": np.round(img.affine, 6).tolist(),
                    "seg_affine": np.round(seg.affine, 6).tolist(),
                    "img_qform": np.round(img_q, 6).tolist() if img_q is not None else None,
                    "img_sform": np.round(img_s, 6).tolist() if img_s is not None else None,
                    "seg_qform": np.round(seg_q, 6).tolist() if seg_q is not None else None,
                    "seg_sform": np.round(seg_s, 6).tolist() if seg_s is not None else None,
                }
                affected_details.append(detail)

                # Save visual overlays for BMC Case06, first 4 RUNMC cases, and last RUNMC case
                if site_dir.name == "BMC" or case_id in (
                    "Case00", "Case01", "Case02", "Case15", "Case29"
                ):
                    _save_triplanar_overlay(
                        img_data,
                        seg_data,
                        f"{site_dir.name} {case_id} | img={img_ax} seg={seg_ax} | aff_diff={affine_max_diff:.2e}",
                        overlays_dir / f"{site_dir.name}_{case_id}_raw_voxel_overlay.png",
                    )

    # Also save 1 valid reference overlay from HK for comparison
    hk_ref = raw_root / "HK" / "Case38.nii.gz"
    hk_ref_seg = raw_root / "HK" / "Case38_segmentation.nii.gz"
    if hk_ref.is_file() and hk_ref_seg.is_file():
        _save_triplanar_overlay(
            nib.load(str(hk_ref)).get_fdata(dtype=np.float32),
            nib.load(str(hk_ref_seg)).get_fdata(dtype=np.float32),
            "HK Case38 (Reference Valid Pair)",
            overlays_dir / "HK_Case38_reference.png",
        )

    csv_path = diag_dir / "all_116_cases_diagnosis.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    affected_json = diag_dir / "affected_31_cases_details.json"
    with affected_json.open("w", encoding="utf-8") as f:
        json.dump(affected_details, f, indent=2)

    print(f"Total cases inspected: {len(rows)}")
    print(f"Affected cases (affine_allclose=False or shape mismatch): {len(affected_details)}")
    for d in affected_details[:5]:
        print(
            f"  [{d['site']} {d['case_id']}] shape={d['img_shape']} "
            f"ax=({d['img_axcodes']} vs {d['seg_axcodes']}) "
            f"codes_img=(q={d['img_qcode']},s={d['img_scode']}) "
            f"codes_seg=(q={d['seg_qcode']},s={d['seg_scode']}) "
            f"rot_diff={d['rot_max_diff']:.3e} trans_diff={d['trans_max_diff']:.3e} "
            f"can_diff={d['canonical_affine_diff']:.3e}"
        )
    # Print summary breakdown across all affected
    bmc_cases = [d for d in affected_details if d["site"] == "BMC"]
    runmc_cases = [d for d in affected_details if d["site"] == "RUNMC"]
    print(f"Affected breakdown: BMC={len(bmc_cases)}, RUNMC={len(runmc_cases)}")
    if runmc_cases:
        max_rot = max(d["rot_max_diff"] for d in runmc_cases)
        max_trans = max(d["trans_max_diff"] for d in runmc_cases)
        ax_pairs = sorted({(d["img_axcodes"], d["seg_axcodes"]) for d in runmc_cases})
        q_s_seg = sorted({(d["seg_qcode"], d["seg_scode"]) for d in runmc_cases})
        q_s_img = sorted({(d["img_qcode"], d["img_scode"]) for d in runmc_cases})
        print(f"  RUNMC max_rot_diff={max_rot:.6e}, max_trans_diff={max_trans:.6e}")
        print(f"  RUNMC axcodes pairs={ax_pairs}")
        print(f"  RUNMC img (q,s)={q_s_img}, seg (q,s)={q_s_seg}")
    if bmc_cases:
        for d in bmc_cases:
            print(f"  BMC {d['case_id']} img_affine={d['img_affine']}")
            print(f"  BMC {d['case_id']} seg_affine={d['seg_affine']}")
            print(f"  BMC {d['case_id']} codes img=(q={d['img_qcode']},s={d['img_scode']}) seg=(q={d['seg_qcode']},s={d['seg_scode']}) com_rel={d['mask_com_rel_xyz']}")


if __name__ == "__main__":
    diagnose_all()
