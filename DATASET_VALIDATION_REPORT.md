# DATASET_VALIDATION_REPORT.md — SAML Multi-Site Prostate MRI Diagnosis & Correction

**Date:** 2026-12-18  
**Raw Dataset Path (Preserved Untouched):** `/home/sharath_sachin_s/SAFE-MedSAM/data/raw/prostate`  
**Corrected Dataset Path (Separate):** `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/processed/prostate_corrected`  
**Full Per-Case CSVs:**
- `results/prostate_diagnosis/all_116_cases_diagnosis.csv`
- `results/prostate_diagnosis/validation_correction_report.csv`

---

## 1. Initial Validation Findings (`scripts/validate_prostate.py`)
- **Total patients across 6 sites:** `116` (`BIDMC`: 12, `BMC`: 30, `HK`: 12, `I2CVB`: 19, `RUNMC`: 30, `UCL`: 13)
- **Initially valid pairs:** `85 / 116` (`BIDMC`: 12, `BMC`: 29, `HK`: 12, `I2CVB`: 19, `RUNMC`: 0, `UCL`: 13)
- **Affine-mismatched pairs:** `31 / 116` (`BMC Case06` + all `30` `RUNMC` patients)

---

## 2. Root-Cause Diagnosis (Header Math + Tri-Planar Visual Inspection)

### A. BMC `Case06` (1 case)
- **Dimensions & Orientation:** Identical `(384, 384, 32)`, `LPS` orientation, `qform_code=1, sform_code=0`, spacing `(0.4167, 0.4167, 3.0) mm`.
- **Header Difference:** `rot_max_diff = 9.59e-7`, `trans_max_diff = 2.29e-5 mm` (32-bit floating-point serialization rounding in the NIfTI header).
- **Visual Verification:** `results/prostate_diagnosis/overlays/BMC_Case06_raw_voxel_overlay.png` confirms exact voxel-to-voxel alignment across axial, sagittal, and coronal views.

### B. RUNMC `Case00`–`Case29` (30 cases)
- **Dimensions & Orientation:** Identical `(384, 384, Z)`, identical rotation/spacing (`rot_max_diff <= 4.01e-6`), `LPS` orientation, `qform_code=1, sform_code=0`.
- **Header Difference:** Systematic sub-voxel translation offset in `seg.affine[:3, 3]` equal to exactly `[0.6, 0.6, 0.5]` voxels (29 cases) and `[0.75, 0.75, 0.5]` voxels (`Case18`), corresponding to `1.77–2.01 mm` along Z (half of the `3.6–4.0 mm` slice thickness) and `0.18–0.51 mm` in X/Y.
- **Visual Verification (Voxel-Aligned vs. World-Resampled):**
  - Inspected `RUNMC_Case00_voxel_vs_resampled.png`, `RUNMC_Case15_voxel_vs_resampled.png`, and `RUNMC_Case18_voxel_vs_resampled.png` across apex, mid-gland, and base slices.
  - **Key finding:** In raw voxel coordinates, the mask traces the exact prostate capsule and apex/base slices (e.g., `Case18 Z=17` bilobed base inside the bladder, `Case15 Z=15` base). World-coordinate resampling (`resample_from_to(..., order=0)`) erroneously shifts the mask by 1 full slice (`Z-1`) and 1 in-plane pixel, deleting the prostate base and shifting contours outside the capsule.
  - **Diagnosis:** The mask voxel arrays are already spatially aligned with the MRI voxel grid; the `seg_affine` origin carries a half-slice/sub-voxel conversion metadata artifact.

---

## 3. Applied Corrections & Post-Correction Validation
- **Preservation:** All 116 original raw NIfTI files remain untouched.
- **85 valid cases:** Symlinked directly into `prostate_corrected/`.
- **31 header-offset cases (`BMC Case06` + `RUNMC Case00..Case29`):** Mask voxel data preserved without resampling; mask NIfTI `qform`/affine synchronized to the corresponding image affine (`qform_code=1, sform_code=0`).
- **Quarantined cases:** `0` (all 31 cases had unambiguous metadata causes verified visually).
- **Label Harmonization Note:** `BIDMC`, `HK`, `I2CVB`, and `UCL` use `[0, 1]` (whole prostate), whereas `BMC` uses `[0, 1, 2]` and `RUNMC` uses `[0, 1, 2]` or `[0, 2]` (zonal labels). Downstream multi-site training/evaluation maps `mask > 0` to binary whole-prostate segmentation.
- **Post-Correction Validation (`scripts/validate_prostate.py --root .../prostate_corrected`):**
  - **Total patients:** `116`
  - **Valid image-mask pairs:** `116 / 116` (`BIDMC`: 12, `BMC`: 30, `HK`: 12, `I2CVB`: 19, `RUNMC`: 30, `UCL`: 13)
  - **Validated axial slices:** `3887`
  - **Errors:** `0` (`DATASET VALIDATION SUCCESSFUL`)
