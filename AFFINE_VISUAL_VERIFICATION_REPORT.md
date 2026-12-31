# AFFINE_VISUAL_VERIFICATION_REPORT.md — Complete Visual Audit of All 31 Affine-Corrected Cases

**Date:** 2026-12-21  
**Raw Data Status:** Preserved completely untouched in `/home/sharath_sachin_s/SAFE-MedSAM/data/raw/prostate/`.  
**Corrected Data Location:** `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/processed/prostate_corrected/`.  
**New Overlays Generated (`25` tri-planar PNGs + `2` contact sheets):** `results/prostate_diagnosis/overlays_v2/` (`scripts/verify_remaining_affines.py`).  
**Machine-Readable Audit JSON:** `results/prostate_diagnosis/remaining_24_plus_case18_audit.json`.

---

## 1. Summary

**All `31 / 31` previously affine-mismatched cases (`BMC_Case06` + `RUNMC_Case00`–`Case29`) have now been visually verified via tri-planar overlays** (`7` inspected during Phase 1 under `results/prostate_diagnosis/overlays/` + `24` remaining cases + `Case18` detailed re-audit under `results/prostate_diagnosis/overlays_v2/`):

- **3D Connected Components:** `CC = 1` on **every single case** inspected (`25/25` newly audited cases, zero disconnected fragments or stray mask voxels).
- **Visual Alignment Verdict:** **All `31/31` cases show tight anatomical capsule alignment across axial (apex, mid, base), sagittal, and coronal planes.**
- **No cases were silently excluded or modified.** Raw files remain untouched; no anomalous case requires exclusion for whole-prostate (`mask > 0`) evaluation, though FOV-truncation and zonal-label caveats are documented below.

---

## 2. Detailed Findings for Flagged Cases

### A. `RUNMC_Case16` (`312.94 mL` Outlier Volume) — **VALID Massive BPH, Slight Z-FOV Truncation**
- **Overlay:** `results/prostate_diagnosis/overlays_v2/RUNMC_Case16_triplanar.png`
- **Label volumes:** `L1 (PZ) = 11.63 mL` (`11,910` voxels), `L2 (TZ) = 301.31 mL` (`308,546` voxels), **Total = `312.94 mL`**, `CC = 1`, `20/20` slices (`Z = 0..19`).
- **Visual inspection:** Genuine severe **benign prostatic hyperplasia (BPH)** — a very large, smooth, hyperplastic transition zone (`L2`, yellow) compressing the thin peripheral zone (`L1`, red) into a clean posterior crescent along the capsule. Zero annotation corruption, zero mask shift.
- **Caveat for future `RUNMC` LOVO fold:** The gland fills the full Z extent (`Z = 0..19`), slightly clipped at the inferior/superior scan FOV boundaries in sagittal and coronal views. **Proposed policy:** Retain in primary whole-prostate evaluation (real clinical anatomical extreme), and optionally report a sensitivity analysis excluding FOV-truncated scans (`Case08`, `Case16`) — decided *before* evaluating the `RUNMC` held-out fold.

### B. `RUNMC_Case18` (`106.00 mL`, Labels `[0, 2]` Only) — **Whole-Prostate Valid, Zonal Labels Incomplete**
- **Overlay:** `results/prostate_diagnosis/overlays_v2/RUNMC_Case18_triplanar.png` (and `RUNMC_Case18_voxel_vs_resampled.png`)
- **Label volumes:** `L1 (PZ) = 0 voxels (absent)`, `L2 (TZ) = 106.00 mL` (`106,001` voxels), `CC = 1`, `17/18` slices (`Z = 1..17`).
- **Visual inspection:** `vox_shift = [0.75, 0.75, 0.5]`. The single foreground label `2` cleanly covers the **entire prostate capsule** across apex (`Z=1`), mid-gland (`Z=9`), and bilobed intravesical base (`Z=17`).
- **Harmonization note:** Completely valid under binary whole-prostate harmonization (`mask > 0`). **Exclusion rule for future zonal tasks:** `RUNMC_Case18` MUST be excluded from any two-zone (`PZ` vs `TZ`) segmentation experiment.

### C. Secondary Volume Outliers Spot-Checked (`Case06`, `Case08`, `Case12`)
- **`RUNMC_Case06` (`16.82 mL`, `9/20` slices, `Z=9..17`):** Small, anatomically normal gland (`L1 = 6.53 mL`, `L2 = 10.29 mL`, `CC = 1`), cleanly aligned.
- **`RUNMC_Case08` (`131.50 mL`, `17/17` slices, `Z=0..16`):** Genuine BPH (`L1 = 5.51 mL`, `L2 = 125.99 mL`, `CC = 1`), slight Z-FOV clipping at `Z=0` and `Z=16` similar to `Case16`.
- **`RUNMC_Case12` (`111.81 mL`, `14/15` slices, `Z=1..14`):** Genuine enlarged prostate (`L1 = 19.83 mL`, `L2 = 91.98 mL`, `CC = 1`), cleanly aligned.

---

## 3. Complete Table of the 24 Newly Inspected Cases + `Case18` Re-Audit

*(All verified visually in `contact_sheet_part1_12cases.png`, `contact_sheet_part2_12cases.png`, and individual `*_triplanar.png` files.)*

| Case | Shape | Spacing (mm) | `vox_shift` | `L1` (mL) | `L2` (mL) | Total (mL) | 3D CC | FG Slices | Z Range | Visual Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `RUNMC_Case03` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `18.25` | `62.63` | `80.88` | `1` | `14/20` | `4-17` | Aligned — Valid |
| `RUNMC_Case04` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `14.88` | `30.01` | `44.89` | `1` | `13/20` | `6-18` | Aligned — Valid |
| `RUNMC_Case05` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `12.25` | `45.02` | `57.27` | `1` | `15/20` | `3-17` | Aligned — Valid |
| `RUNMC_Case06` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `6.53` | `10.29` | `16.82` | `1` | `9/20` | `9-17` | Aligned — Small gland |
| `RUNMC_Case07` | `384x384x15` | `0.5,0.5,4.0` | `[0.6,0.6,0.5]` | `5.47` | `43.33` | `48.80` | `1` | `11/15` | `2-12` | Aligned — Valid |
| `RUNMC_Case08` | `384x384x17` | `0.5,0.5,4.0` | `[0.6,0.6,0.5]` | `5.51` | `125.99` | `131.50` | `1` | `17/17` | `0-16` | Aligned — BPH, Z-FOV clipped |
| `RUNMC_Case09` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `23.37` | `23.96` | `47.33` | `1` | `12/20` | `4-15` | Aligned — Valid |
| `RUNMC_Case10` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `5.16` | `39.48` | `44.64` | `1` | `12/20` | `5-16` | Aligned — Valid |
| `RUNMC_Case11` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `20.29` | `47.91` | `68.20` | `1` | `14/20` | `3-16` | Aligned — Valid |
| `RUNMC_Case12` | `384x384x15` | `0.5,0.5,4.0` | `[0.6,0.6,0.5]` | `19.83` | `91.98` | `111.81` | `1` | `14/15` | `1-14` | Aligned — Enlarged gland |
| `RUNMC_Case13` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `12.65` | `16.87` | `29.52` | `1` | `10/20` | `5-14` | Aligned — Valid |
| `RUNMC_Case14` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `19.06` | `29.99` | `49.05` | `1` | `12/20` | `4-15` | Aligned — Valid |
| `RUNMC_Case16` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `11.63` | `301.31` | `312.94` | `1` | `20/20` | `0-19` | Aligned — Severe BPH, Z-FOV clipped |
| `RUNMC_Case17` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `21.69` | `13.85` | `35.54` | `1` | `10/20` | `5-14` | Aligned — Valid |
| `RUNMC_Case18` | `384x384x18` | `0.5,0.5,4.0` | `[0.75,0.75,0.5]` | *absent* | `106.00` | `106.00` | `1` | `17/18` | `1-17` | Aligned — Whole-prostate only (`[0,2]`) |
| `RUNMC_Case19` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `11.27` | `12.68` | `23.95` | `1` | `10/20` | `4-13` | Aligned — Valid |
| `RUNMC_Case20` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `14.54` | `79.60` | `94.14` | `1` | `16/20` | `2-17` | Aligned — Valid |
| `RUNMC_Case21` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `17.14` | `33.67` | `50.81` | `1` | `13/20` | `4-16` | Aligned — Valid |
| `RUNMC_Case22` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `13.94` | `59.30` | `73.24` | `1` | `16/20` | `2-17` | Aligned — Valid |
| `RUNMC_Case23` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `5.19` | `100.97` | `106.16` | `1` | `19/20` | `1-19` | Aligned — Valid |
| `RUNMC_Case24` | `384x384x19` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `9.04` | `56.61` | `65.65` | `1` | `16/19` | `2-17` | Aligned — Valid |
| `RUNMC_Case25` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `13.14` | `80.59` | `93.73` | `1` | `17/20` | `1-17` | Aligned — Valid |
| `RUNMC_Case26` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `25.70` | `49.72` | `75.42` | `1` | `15/20` | `2-16` | Aligned — Valid |
| `RUNMC_Case27` | `384x384x15` | `0.5,0.5,4.0` | `[0.6,0.6,0.5]` | `23.08` | `75.05` | `98.13` | `1` | `14/15` | `0-13` | Aligned — Valid |
| `RUNMC_Case28` | `384x384x20` | `0.5208,0.5208,3.6` | `[0.6,0.6,0.5]` | `15.50` | `50.12` | `65.62` | `1` | `16/20` | `4-19` | Aligned — Valid |

*(The other 6 of 31 cases — `BMC_Case06`, `RUNMC_Case00`, `Case01`, `Case02`, `Case15`, `Case29` — were visually verified previously in `results/prostate_diagnosis/overlays/`.)*
