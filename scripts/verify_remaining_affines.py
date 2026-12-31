"""Phase 6: Visual verification overlays for all 24 previously uninspected RUNMC cases,
plus detailed label/volume audit of RUNMC_Case16, RUNMC_Case18, and Case06/08/12.

Preserves all raw NIfTI data and existing diagnosis overlays untouched.
Writes new overlays to results/prostate_diagnosis/overlays_v2/ and a JSON audit summary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.preprocessing.nifti_utils import normalize_mri_slice

ALREADY_VERIFIED_RAW = {
    ("BMC", "Case06"),
    ("RUNMC", "Case00"),
    ("RUNMC", "Case01"),
    ("RUNMC", "Case02"),
    ("RUNMC", "Case15"),
    ("RUNMC", "Case18"),
    ("RUNMC", "Case29"),
}


def _save_triplanar_and_slices_overlay(
    img_3d: np.ndarray,
    seg_3d: np.ndarray,
    spacing: tuple[float, float, float],
    title: str,
    out_png: Path,
) -> Dict[str, Any]:
    fg_coords = np.argwhere(seg_3d > 0)
    if fg_coords.size == 0:
        return {"empty": True}

    z_min, z_max = int(fg_coords[:, 2].min()), int(fg_coords[:, 2].max())
    z_mid = int(np.round(fg_coords[:, 2].mean()))
    x_mid = int(np.round(fg_coords[:, 0].mean()))
    y_mid = int(np.round(fg_coords[:, 1].mean()))

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    # Row 1: apex (z_min), mid (z_mid), base (z_max) axial views
    for col, (z_idx, lbl) in enumerate([(z_min, f"Apex Z={z_min}"), (z_mid, f"Mid Z={z_mid}"), (z_max, f"Base Z={z_max}")]):
        ax = axes[0, col]
        sl = normalize_mri_slice(img_3d[:, :, z_idx], as_uint8=True)
        m = seg_3d[:, :, z_idx]
        ax.imshow(sl, cmap="gray")
        if np.any(m == 1):
            ax.contour(m == 1, levels=[0.5], colors="red", linewidths=1.2)
        if np.any(m == 2):
            ax.contour(m == 2, levels=[0.5], colors="yellow", linewidths=1.2)
        if not np.any(m == 1) and not np.any(m == 2) and np.any(m > 0):
            ax.contour(m > 0, levels=[0.5], colors="cyan", linewidths=1.2)
        ax.set_title(lbl)
        ax.axis("off")

    # Row 2: axial mid zoomed, sagittal, coronal with physical aspect ratio
    zoom_ax = axes[1, 0]
    ys, xs = np.where(seg_3d[:, :, z_mid] > 0)
    pad = 40
    y0, y1 = max(0, int(ys.min()) - pad), min(img_3d.shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(img_3d.shape[1], int(xs.max()) + pad)
    zoom_ax.imshow(normalize_mri_slice(img_3d[y0:y1, x0:x1, z_mid], as_uint8=True), cmap="gray")
    mz = seg_3d[y0:y1, x0:x1, z_mid]
    if np.any(mz == 1):
        zoom_ax.contour(mz == 1, levels=[0.5], colors="red", linewidths=1.2)
    if np.any(mz == 2):
        zoom_ax.contour(mz == 2, levels=[0.5], colors="yellow", linewidths=1.2)
    zoom_ax.set_title(f"Mid Zoom (Z={z_mid})")
    zoom_ax.axis("off")

    sag_ax = axes[1, 1]
    sag_img = normalize_mri_slice(img_3d[x_mid, :, :].T, as_uint8=True)
    sag_m = seg_3d[x_mid, :, :].T
    sag_ax.imshow(sag_img, cmap="gray", origin="lower", aspect=spacing[2] / spacing[1])
    if np.any(sag_m > 0):
        sag_ax.contour(sag_m > 0, levels=[0.5], colors="cyan", linewidths=1.0)
    sag_ax.set_title(f"Sagittal (X={x_mid})")
    sag_ax.axis("off")

    cor_ax = axes[1, 2]
    cor_img = normalize_mri_slice(img_3d[:, y_mid, :].T, as_uint8=True)
    cor_m = seg_3d[:, y_mid, :].T
    cor_ax.imshow(cor_img, cmap="gray", origin="lower", aspect=spacing[2] / spacing[0])
    if np.any(cor_m > 0):
        cor_ax.contour(cor_m > 0, levels=[0.5], colors="cyan", linewidths=1.0)
    cor_ax.set_title(f"Coronal (Y={y_mid})")
    cor_ax.axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=115, bbox_inches="tight")
    plt.close(fig)

    return {
        "z_min": z_min,
        "z_mid": z_mid,
        "z_max": z_max,
        "n_fg_slices": int(len(np.unique(fg_coords[:, 2]))),
        "total_slices": int(img_3d.shape[2]),
    }


def _make_contact_sheet(image_paths: List[Path], out_png: Path, title: str) -> None:
    cols = 4
    rows = int(np.ceil(len(image_paths) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, p in zip(axes_flat, image_paths):
        im = plt.imread(p)
        ax.imshow(im)
        ax.set_title(p.stem.replace("_triplanar", ""), fontsize=9)
        ax.axis("off")
    for ax in axes_flat[len(image_paths) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    paths = get_paths()
    raw_root = paths.prostate_raw_dir
    out_dir = paths.results_dir / "prostate_diagnosis" / "overlays_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    details_path = paths.results_dir / "prostate_diagnosis" / "affected_31_cases_details.json"
    details = json.loads(details_path.read_text(encoding="utf-8"))

    results: List[Dict[str, Any]] = []
    sheet_paths: List[Path] = []

    for rec in details:
        site = rec["site"]
        cid = rec["case_id"]
        if (site, cid) in ALREADY_VERIFIED_RAW and cid != "Case18":
            continue

        img_path = raw_root / site / rec["image_file"]
        seg_path = raw_root / site / rec["mask_file"]
        img_nii = nib.load(str(img_path))
        seg_nii = nib.load(str(seg_path))
        img_3d = img_nii.get_fdata(dtype=np.float32)
        seg_3d = np.rint(seg_nii.get_fdata(dtype=np.float32)).astype(np.int16)
        spacing = tuple(float(x) for x in img_nii.header.get_zooms()[:3])
        vox_ml = (spacing[0] * spacing[1] * spacing[2]) / 1000.0

        vals, cnts = np.unique(seg_3d, return_counts=True)
        label_counts = {int(v): int(c) for v, c in zip(vals, cnts)}
        label_vol_ml = {int(v): round(float(c * vox_ml), 2) for v, c in zip(vals, cnts) if v > 0}
        fg_total_ml = round(float(sum(label_vol_ml.values())), 2)
        # Connected components check on whole-prostate binary mask
        from scipy import ndimage
        cc_lbl, n_cc = ndimage.label(seg_3d > 0)
        cc_sizes = sorted([int(np.sum(cc_lbl == i)) for i in range(1, n_cc + 1)], reverse=True)

        # Compute voxel shift between img and seg headers
        vox_shift = np.round(
            np.linalg.solve(img_nii.affine[:3, :3], img_nii.affine[:3, 3] - seg_nii.affine[:3, 3]),
            4,
        ).tolist()

        out_png = out_dir / f"{site}_{cid}_triplanar.png"
        title = (
            f"{site} {cid} | Vol={fg_total_ml:.1f} mL | Labels={sorted(label_counts.keys())} | "
            f"vox_shift={vox_shift} | CC={n_cc} (red=L1, yellow=L2)"
        )
        slice_info = _save_triplanar_and_slices_overlay(img_3d, seg_3d, spacing, title, out_png)

        results.append(
            {
                "site": site,
                "case_id": cid,
                "shape": list(img_3d.shape),
                "spacing_mm": [round(x, 4) for x in spacing],
                "vox_shift": vox_shift,
                "label_voxel_counts": label_counts,
                "label_volumes_ml": label_vol_ml,
                "total_fg_vol_ml": fg_total_ml,
                "n_connected_components_3d": n_cc,
                "largest_cc_voxels": cc_sizes[:5],
                "overlay_png": str(out_png.relative_to(paths.project_root)),
                **slice_info,
            }
        )
        if cid != "Case18":
            sheet_paths.append(out_png)

    # Create two clean 12-case contact sheets for visual inspection
    _make_contact_sheet(
        sheet_paths[:12],
        out_dir / "contact_sheet_part1_12cases.png",
        "Remaining RUNMC Affine-Corrected Cases (Part 1 of 2 — Red=L1, Yellow=L2, Cyan=Whole)",
    )
    _make_contact_sheet(
        sheet_paths[12:],
        out_dir / "contact_sheet_part2_12cases.png",
        "Remaining RUNMC Affine-Corrected Cases (Part 2 of 2 — Red=L1, Yellow=L2, Cyan=Whole)",
    )

    summary_out = paths.results_dir / "prostate_diagnosis" / "remaining_24_plus_case18_audit.json"
    summary_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"GENERATED {len(results)} overlays + 2 contact sheets -> {out_dir}")
    for r in results:
        if r["case_id"] in ("Case06", "Case08", "Case12", "Case16", "Case18"):
            print("SPECIAL:", json.dumps(r))


if __name__ == "__main__":
    main()
