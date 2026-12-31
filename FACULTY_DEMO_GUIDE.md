# FACULTY_DEMO_GUIDE.md — SAFE-MedSAM Prototype Demonstration Guide

> **Disclaimer:** *Research prototype — not intended for clinical diagnosis or treatment.*  
> **Course:** 22AIE213 — Machine Learning Capstone | **Problem ID:** MD4 | **Team:** 51 | **Student:** S Sharath Sachin S (`CH.SC.U4AIE25071`)  
> **Institution:** Amrita Vishwa Vidyapeetham, Chennai Campus

---

## 1. Quick Startup & URLs

Run the **Backend** inside Ubuntu WSL (`medsam_env`) and the **Frontend** in Windows PowerShell:

### Terminal 1 — FastAPI Backend (Ubuntu WSL)
```bash
cd "/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM"
/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- **API Docs (Swagger UI):** `http://127.0.0.1:8000/docs`
- **Health Endpoint:** `http://127.0.0.1:8000/api/health`

### Terminal 2 — React + Vite Frontend (Windows PowerShell)
```powershell
Set-Location "C:\Users\SHARATH SACHIN S\Desktop\SAFE-MedSAM\frontend"
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```
- **Web Workstation URL:** `http://127.0.0.1:5173/`

---

## 2. Five-Minute Live Demo Walkthrough

1. **Dashboard (`/`)**
   - Verify the top status pills show **API Connected**, **MedSAM ViT-B Checkpoint Loaded (`375 MB`)**, **Trained Source Adapter Loaded (`70,208` trainable params = `0.0748%`)**, and **NVIDIA RTX 3050 GPU Online**.
   - Emphasize that the `93.7M`-parameter MedSAM backbone stays frozen; only the lightweight residual bottleneck adapters update.

2. **Dataset Explorer (`/datasets`)**
   - Show the **SAML Multi-Site Prostate MRI** dataset (`116` patients, `6` acquisition sites: `BIDMC`, `BMC`, `HK`, `I2CVB`, `RUNMC`, `UCL`), with `HK` (`12` unseen patients) held out strictly for zero-label target evaluation.
   - Mention the `31` raw affine header mismatches diagnosed (`BMC Case06` float rounding + `RUNMC Case00..Case29` `[0.6, 0.6, 0.5]` / `[0.75, 0.75, 0.5]` sub-voxel origin offsets) and resolved cleanly in `prostate_corrected/` (`116/116` valid, `3,887` axial slices).

3. **Segmentation Studio (`/studio`) — Live End-to-End Inference on Real HK MRI**
   - Upload a real held-out `HK` NIfTI volume (for example `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/processed/prostate_corrected/HK/Case38.nii.gz` copied/selected from WSL or Windows).
   - Scroll to a mid-gland slice (e.g., `Z = 12`), draw or enter a bounding box around the prostate, select **B5 (SAFE-MedSAM)**, and click **Run Segmentation**.
   - Show the live result panel:
     - `is_demonstration = false` (real GPU run, `~2.76 GB` peak interactive VRAM because ViT-B encodes the uncached 1024x1024 slice live).
     - Side-by-side masks: **B0 Zero-Shot MedSAM**, **B1 Source Adapter**, and **B5 SAFE-MedSAM**.
     - **3-step episodic TTA trajectory** (`entropy + prompt consistency` decreasing, then exact adapter reset between slices).
     - **Safety Gate decision**: inspect `pre_entropy -> post_entropy`, `pre_post_dice`, `relative_fg_change`, `prompt_consistency_l2`, `adapter_l2_drift`, and whether the update was **Accepted** or **Rolled Back**.

4. **TTA Monitor (`/tta`) & Safety Centre (`/safety`)**
   - Walk through the safety gate rules calibrated strictly on `source_val` (`quantile = 0.90`, `min_pre_post_dice = 0.9236`, `max_relative_fg_change = 0.1285`, `max_post_entropy = 0.00226`).
   - Show how rollback restores exact pre-adaptation adapter parameters (`B1` weights) when any safety check fails.

5. **Model Comparison (`/comparison`) & Analytics (`/analytics`)**
   - Show the 6-method `B0`–`B5` benchmark table (`HK` held out, `12` patients):
     - **Label-Free (`source_predicted`) Protocol** vs. **Oracle-Box Upper Bound**.
   - Point out the diagnostic figures in `results/figures/` and `results/metrics/prostate_HK_label_free/overlays/HK_Case41_z12.png`.

---

## 3. Expected Faculty Q&A & Honest Scientific Defense

### Q1. "Did SAFE-MedSAM (B5) beat everything?"
- **Honest answer:** No — and reporting that honestly is good science:
  - **B5 beats zero-shot MedSAM (`B0`)** in both protocols (`0.7658` vs `0.7564` label-free; `0.9273` vs `0.9114` oracle, cutting HD95 from `2.939 mm` to `2.368 mm`).
  - **Under oracle boxes**, ungated TTA (`B4`) harms strong `B1` predictions (`0.9330 -> 0.9230`), and **B5's rollback (`22.0%` rolled back) recovers nearly half of that negative transfer (`0.9230 -> 0.9273`)**.
  - **However, B5 does not beat `B1` (`0.7661` label-free; `0.9330` oracle) or `B2` (`0.7703` label-free)** because source-calibrated thresholds (`max_post_entropy = 0.00226`) were too conservative under `HK` domain shift (`25.8%` rollbacks).

### Q2. "Why is label-free Dice (`~0.766`) ~0.16 lower than oracle-box Dice (`~0.933`)?"
- **Honest answer:** It is a **2D bounding-box localization bottleneck**, not a segmentation-decoder failure. `HK_Case41_z12.png` clearly shows an **endorectal coil** artifact inside `HK` scans: our source-trained `CoarseProstateUNet` wraps both the coil balloon and the prostate inside one box, causing `~0.609` 3D Dice vs `0.943` when given a tight oracle box.

### Q3. "How do you guarantee zero target-label leakage?"
- Patient-level LOVO splits (`assert_no_patient_or_vendor_leakage` in `src/preprocessing/manifests.py`), `CoarseProstateUNet` trained only on the 5 source sites, `include_mask=False` in `ProstateSliceDataset` during target inference/TTA, and safety thresholds calibrated strictly on `source_val`. Target NIfTI masks are loaded only at the final 3D metric step after predictions finish.

### Q4. "Why did you fix 31 mask headers without resampling?"
- `BMC Case06` had `float32` header rounding (`2.29e-5 mm`), and `RUNMC Case00..29` had a `[0.6, 0.6, 0.5]` / `[0.75, 0.75, 0.5]` sub-voxel origin shift (`1.77–2.01 mm` along Z). Tri-planar overlays (`RUNMC_Case00/15/18_voxel_vs_resampled.png`) proved that world-coordinate resampling deletes the prostate base slice and shifts contours off the capsule, whereas synchronizing mask qform/affine preserves exact anatomical alignment across all `116/116` cases.
