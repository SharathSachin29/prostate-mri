# PROGRESS.md — SAFE-MedSAM Milestone Tracker

**Last Updated:** 2026-12-18

## Completed Phases
1. **Phase 1 — Prostate MRI Dataset Diagnosis & Correction (`116/116` Valid):**
   - Diagnosed all 31 affine mismatches: `BMC Case06` (float32 header rounding `2.29e-5 mm`) and `RUNMC Case00..Case29` (sub-voxel `[0.6, 0.6, 0.5]` / `[0.75, 0.75, 0.5]` origin metadata offset on already voxel-aligned masks, proven via apex/mid/base tri-planar overlays).
   - Preserved raw data untouched; saved corrected NIfTI headers separately under `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/processed/prostate_corrected`.
   - Verified `116/116` valid pairs (`3887` axial slices, `0` errors) via `scripts/validate_prostate.py`.
2. **Phase 2 — Splitting, Source-Only Box Locator & Embedding Cache:**
   - Generated patient-level LOVO splits for all 6 sites (`BIDMC`, `BMC`, `HK`, `I2CVB`, `RUNMC`, `UCL`) under `data/splits/prostate/`.
   - Trained source-only `CoarseProstateUNet` (`checkpoints/box_locator_HK.pth`) strictly on the 5 source sites for target-label-free prompt generation.
   - Cached `1,889` unique `float16` MedSAM `(256, 64, 64)` embeddings (`~3.42 GB`) for the `HK` fold.
3. **Phases 3 & 4 — Sanity Check & Source-Domain Adapter Training:**
   - 8-slice sanity check passed (`train_loss 0.1280 -> 0.0436`, `val_dice 0.8841`).
   - Full 5-site adapter training (`lr=1e-4`, `grad_accum=4`, `dim=64`, `seed=42`) resumed cleanly at Epoch 2 and early-stopped at Epoch 9 (`best_val_dice = 0.93805`, `peak_alloc_mb = 441.91 MiB`), saving `checkpoints/adapter_best.pth`.
4. **Phases 5 & 6 — `B0`–`B5` Evaluation on Unseen `HK` Site (12 Patients):**
   - Executed both target-label-free predicted-box protocol (`B0=0.7564`, `B1=0.7661`, `B2=0.7703`, `B3=0.7676`, `B4=0.7694`, `B5=0.7658`) and separate oracle upper-bound reference (`B0=0.9114`, `B1=0.9330`, `B4=0.9230`, `B5=0.9273`).
   - Generated comparison tables, training curves, site-wise performance charts, and overlay visualizations.
5. **Phase 7 — FastAPI + React Workstation Integration:**
   - Updated `backend/service.py` and `frontend/src/pages/` (`DashboardPage`, `DatasetExplorerPage`, `ModelComparisonPage`, `AnalyticsPage`, `SegmentationStudioPage`) to serve validated prostate dataset splits, trained `adapter_best.pth`, and real evaluation metrics.

## Remaining / Deferred Scope
- Remaining 5 LOVO folds (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`) beyond the `HK` prototype fold.
- M&Ms cardiac MRI dataset (pending external dataset download), full-backbone MedSAM fine-tuning, and `nnU-Net` baselines.
