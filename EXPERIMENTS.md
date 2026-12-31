# EXPERIMENTS.md — SAFE-MedSAM Experiment Log

> All entries in this file reflect **actually executed** commands and observed outputs. Synthetic engineering smoke tests are strictly separated from real medical imaging results.

## 1. Full Engineering Test Suite Verification (2026-12-15)
- **Command:** `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python -m unittest discover -s tests -p "test_*.py" -v`
- **Status:** Passed (`Ran 12 tests in 49.499s — OK`)
- **Verified Measurements:**
  - **Zero-shot MedSAM parity (`cast_uint8=True`):** `total_params=93,735,472`, `fg_pixels=4888` (exact match to upstream `seg_img_demo.png`), `peak_vram_mb=3117.7 MiB` (allocated).
  - **Adapter Parameter Counts:**
    - `ResidualBottleneckAdapter(bottleneck_dim=32)`: `26,016` params (`0.0277%` of `93,761,488`)
    - `ResidualBottleneckAdapter(bottleneck_dim=64)`: `70,208` params (`0.0748%` of `93,805,680` total; `93,735,472` frozen)
  - **Synthetic Training Engineering Smoke Test *(NOT medical performance)*:**
    - 3-epoch cached-embedding run + 1-epoch checkpoint resume (`epochs_completed=4`) + 1-epoch non-cached full-forward run.
    - Cached-embedding training: `train_loss 0.8945 -> 0.5824`, `peak_alloc=441.9 MiB`, `peak_reserved=3146.0 MiB`.
    - Non-cached full-encoder training: `peak_alloc=1581.4 MiB`, `peak_reserved=3148.0 MiB`.
  - **Synthetic NIfTI, Splits, Metrics, TTA & Safety Tests:**
    - Verified canonical NIfTI alignment, `order=0` label resizing, zero patient/vendor leakage assertions, `2.0 MiB/slice` `float16` cache estimation, exact 3D physical-spacing HD95 (`6.0 mm` for 2-voxel shift at `(3.0, 1.0, 1.0)` spacing), exact Dice (`0.5`), AUROC (`1.0` and `None` on single-class), label-free episodic TTA updates, and exact adapter + optimizer rollback on forced safety rejection.

## 2. End-to-End Integration & Streamlit Startup Verification (2026-12-15)
- **Command:** `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python -m unittest discover -s tests -p "test_*.py" -v`
- **Status:** Passed (`Ran 13 tests in 327.929s — OK`)
- **Streamlit Headless Startup Check:** `streamlit run app/app.py --server.headless true --server.port 8509` returned `ok` on `/_stcore/health` (`STREAMLIT_HEALTH_OK`).
- **Scope Note:** `test_end_to_end_pipeline_and_streamlit_startup` used temporary synthetic 4D NIfTI volumes strictly for engineering verification of preprocessing, 72/8/20 + LOVO splitting, training, B0–B5 execution, 3D metric reconstruction, and UI import. Real cardiac MRI training remains blocked until M&Ms is downloaded.

## 3. Real M&Ms Source-Domain Training & Cross-Vendor Evaluation (B0–B5)
- *Pending M&Ms dataset acquisition.*
