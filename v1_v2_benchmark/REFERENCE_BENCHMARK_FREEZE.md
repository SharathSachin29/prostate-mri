# REFERENCE_BENCHMARK_FREEZE.md — Official Frozen V1/V2 Prostate MRI Reference Benchmark

**Freeze Date:** 2026-12-23  
**Status:** **`FROZEN — READ-ONLY OFFICIAL REFERENCE BENCHMARK FOR SAFE-MedSAM V3`**  
**SHA-256 Integrity Manifests:**
- `REFERENCE_BENCHMARK_SHA256_MANIFEST.csv` (`257` hashed files, `449,868,798` bytes / `429.0 MiB`)
- `REFERENCE_BENCHMARK_SHA256_MANIFEST.json` (metadata + verification summary)

> **Strict Freeze Policy:** No retraining, retuning, modification of `B0`–`B8`, frontend/backend edits, or architecture changes are permitted in this reference benchmark. All future development proceeds in the separate **SAFE-MedSAM V3** workspace.

---

## 1. GPU Process & Resource Status
- **Background tasks in this session:** `0` running.
- **Unused V1/V2 GPU processes:** `0` running (all V1/V2 resources released).
- **Important note on active external process:** `ps aux` inside WSL detected an active **separate V3 training job** on `pts/0`:
  - `PID 513`: `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python -u scripts/v3_pipeline.py train --run-id v3-003 --sites HK` (`197+ min` runtime, `3479 MiB / 6144 MiB` GPU VRAM).
  - Because this belongs to the separate **SAFE-MedSAM V3** workspace, it was **intentionally preserved untouched** and **not** killed.

---

## 2. Complete Reference Artifact Inventory (`257` SHA-256 Hashed Files)

| Category | File Count | Paths / Contents |
| :--- | :---: | :--- |
| **External Frozen Backbone** | `1` | `/home/sharath_sachin_s/projects/MedSAM-TTA/MedSAM/work_dir/MedSAM/medsam_vit_b.pth` (`375,049,145` bytes) |
| **Fold Checkpoints & Training Logs** | `43` | `checkpoints/prostate_{BIDMC,BMC,HK,I2CVB,RUNMC,UCL}/` (`adapter_best.pth`, `adapter_last.pth`, `training_history.{csv,json}`, `training_done.json`), `checkpoints/box_locator_{6 sites}.pth`, preserved top-level `HK` mirrors (`checkpoints/adapter_best.pth`, `training_history.*`) |
| **Calibration Configs (`6` folds)** | `6` | `configs/calibration_v2_{BIDMC,BMC,HK,I2CVB,RUNMC,UCL}.json` (each independently calibrated on its own `source_val`) |
| **Split Manifests (`6` folds)** | `37` | `data/splits/prostate/all_116_volumes.csv` + `lovo_{6 sites}/{source_train,source_val,target_test}_{volumes,slices}.csv` |
| **Outer Fold Results (`5` folds)** | `20` | `results/outer_folds/fold_{BIDMC,BMC,I2CVB,RUNMC,UCL}/{fold_status.json, fold_summary.json, per_patient_3d_b0_b8.csv, per_slice_decisions.csv}` |
| **Aggregate Results (`n = 104`)** | `5` | `results/all_folds/{aggregate_statistics.json, macro_and_weighted_summary.csv, sitewise_b0_b8_summary.csv, all_patients_5folds_b0_b8.csv, all_patients_6sites_incl_hk_exploratory.csv}` |
| **`HK` Exploratory Results (Separated)** | `22` | `results/metrics/prostate_HK_label_free/`, `results/metrics/prostate_HK_oracle_upper_bound/`, `results/metrics/prostate_HK_v2_exploratory/` (kept strictly separate from the 5 outer folds) |
| **Source-Val Calibration Artifacts** | `2` | `results/metrics/v2_source_calibration/{cached_source_val_features.json, source_val_calibration_results.json}` |
| **Affine Diagnosis & Visual Overlays** | `41` | `results/prostate_diagnosis/` CSVs/JSONs + `overlays/` (`10` PNGs) + `overlays_v2/` (`27` PNGs covering all `31/31` affine-corrected cases) |
| **Publication Figures** | `8` | `results/figures/` (`all_folds_dice_comparison.png`, `sitewise_b0_b8_heatmap.png`, `paired_b8_comparisons_forest.png`, `risk_coverage_curves.png`, `negative_transfer_severity.png`, `prostate_HK_training_curves.png`, `training_curves.png`, `prostate_sitewise_comparison.png`) |
| **Preserved `HK` Prototype Backup** | `49` | `backups/hk_prototype_backup_20261222/` |
| **Reports & Documentation** | `23` | All root `*.md` reports (`FROZEN_OUTER_FOLD_PROTOCOL.md`, `ALL_FOLDS_EXPERIMENT_REPORT.md`, `CROSS_SITE_GENERALIZATION_REPORT.md`, `STATISTICAL_ANALYSIS_REPORT.md`, `TARGET_LEAKAGE_AUDIT.md`, `SAFETY_GATE_GENERALIZATION_REPORT.md`, `TRAINING_RUNTIME_REPORT.md`, `SAFE_MEDSAM_V2_IMPLEMENTATION_REPORT.md`, `SOURCE_VALIDATION_CALIBRATION_REPORT.md`, `SAFETY_GATE_V1_V2_COMPARISON.md`, `SAFETY_GATE_DIAGNOSTIC_REPORT.md`, `AFFINE_VISUAL_VERIFICATION_REPORT.md`, `DATASET_VALIDATION_REPORT.md`, `LIMITATIONS.md`, `FACULTY_DEMO_GUIDE.md`, etc.) |

*Note on predicted masks:* `B0`–`B8` 3D prediction volumes across the `116` patients were evaluated directly in memory to avoid storing thousands of large redundant NIfTI arrays on disk. All persisted visual comparison masks/overlays (`60` PNGs across `results/`) and complete slice-level risk/acceptance records (`per_slice_decisions.csv` for all `2,184` outer-fold slices) are preserved and hashed.

---

## 3. Reproducibility & Integrity Verification (`PASS_EXACT_MATCH`)

Verified purely on CPU from recorded configs and per-patient CSVs (no retraining launched):
- **Outer folds verified:** `BIDMC (12)`, `BMC (30)`, `I2CVB (19)`, `RUNMC (30)`, `UCL (13)` — total **`104` patients**, `target_excluded_verified = true` in all `6` calibration JSONs.
- **Max per-site 3D Dice discrepancy (CSV vs `fold_summary.json`):** **`0.0`**
- **Max per-site 3D IoU discrepancy:** **`0.0`**
- **Max aggregate site-macro & patient-weighted Dice discrepancy (`aggregate_statistics.json`):** **`0.0`**
- **`HK` exploratory V1 (`B0`–`B5`) & V2 (`B6`–`B8`) CSV vs summary discrepancy:** **`PASS` (`<= 1e-4` rounding)**
- **Reference checkpoint independence:** All `6` adapter checkpoints and all `6` box-locator checkpoints have distinct SHA-256 hashes (recorded in `REFERENCE_BENCHMARK_SHA256_MANIFEST.csv`).

---

## 4. Official Frozen Reference Numbers (`5`-Fold Outer LOVO, `n = 104`, `HK` Excluded)

| Method | Site-Macro 3D Dice | Patient-Weighted 3D Dice | Patient-Weighted HD95 (mm) | Site-Macro Rollback | Pat. NT (`<0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B0** | `0.5969` | `0.6180` | `34.674` | `0.0%` | `41.4%` |
| **B1** | `0.6062` | `0.6191` | `34.523` | `0.0%` | — |
| **B2** | `0.6103` | `0.6246` | `34.042` | `0.0%` | `37.5%` |
| **B3** | **`0.6118`** | **`0.6290`** | **`33.372`** | `0.0%` | `32.7%` |
| **B4** | `0.6117` | `0.6262` | `33.883` | `0.0%` | `26.9%` |
| **B5 (V1)** | `0.6049` | `0.6185` | `34.464` | `47.4%` | `62.5%` |
| **B6** | `0.6049` | `0.6187` | `34.451` | `50.9%` | `57.7%` |
| **B7** | **`0.6118`** | `0.6263` | `33.883` | `0.03%` | `26.9%` |
| **B8 (V2)** | `0.6117` | `0.6262` | `33.900` | `12.3%` | **`24.0%`** |

*Separate exploratory `HK` (`n = 12`): `B0=0.7564`, `B1=0.7661`, `B2=0.7703`, `B3=0.7676`, `B4=0.7694`, `B5=0.7658`, `B6=0.7657`, `B7=0.7694`, `B8=0.7694` (`0` rollbacks for `B8`).*

**Formal Declaration:** The SAFE-MedSAM V1/V2 prostate MRI reference benchmark is hereby **frozen** for side-by-side comparison against SAFE-MedSAM V3.
