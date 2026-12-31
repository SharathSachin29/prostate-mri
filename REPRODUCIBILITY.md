# SAFE-MedSAM Prostate MRI — Mandatory Reproducibility Guide

> **Evaluation Scope:** All cross-hospital prostate MRI experiments are strictly **Leave-One-Site-Out (LOSO)** across 6 sites (`HK`, `BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`; 116 patients, 3,887 axial slices, 1,867 foreground slices). Scanner manufacturer metadata is absent (`vendor` and `center` columns in `data/splits/prostate/all_116_volumes.csv` store site codes only), so results are **not** claimed as Leave-One-Vendor-Out (LOVO).

## 1. Environments & Hardware
- **Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,144 MiB` VRAM), Ubuntu WSL2 (`7.4 GiB` RAM + `2.0 GiB` swap).
- **Main venv (`medsam_env`):** `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python` — full freeze at `runs/mandatory/env/medsam_env_freeze.txt`.
- **Isolated `nnU-Net v2` venv (`nnunet_env`):** `/home/sharath_sachin_s/projects/nnunet_env/bin/python` (`nnunetv2==2.9.2`, reuses `medsam_env` PyTorch read-only via `medsam_ro.pth`) — full freeze at `runs/mandatory/env/nnunet_env_freeze.txt`.
- **Foundation checkpoint:** `medsam_vit_b.pth` (`375,049,145` bytes, SHA-256 `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`).
- **Preprocessed data:** `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/processed/prostate_corrected` (`116` patients, canonical `('L','P','S')`, `(384, 384, Z)`). Two float32 affine rounding differences > `1e-4` mm exist in source (`BMC_Case02`, `BMC_Case07`, both `< 1e-3` mm).
- **Shared GPU lock:** `/home/sharath_sachin_s/projects/MedSAM-TTA/gpu_lock.sh` (`flock -x ~/.gpu.lock`).

## 2. Artifact Locations
- **Frozen V1/V2 (`B0–B8`, all 6 sites, `70,208`-param adapter):**
  - Checkpoints: `Desktop/SAFE-MedSAM/checkpoints/prostate_{SITE}/adapter_best.pth` and `box_locator_{SITE}.pth`
  - Results: `Desktop/SAFE-MedSAM/results/all_folds/{macro_and_weighted_summary,sitewise_b0_b8_summary}.csv`
  - Reference receipts: `runs/frozen/desktop-ref/{BMC,I2CVB,RUNMC,UCL}/complete.json`
- **V3 pilot (`v3-003`, `HK` & `BIDMC`):** `runs/v3/v3-003/{HK,BIDMC}/` (`360` 3D NIfTIs)
- **V4 pilot (`v4-001`, `HK` & `BIDMC`):** `runs/v4/v4-001/{HK,BIDMC}/` (`480` 3D NIfTIs)
- **MedSAM Mask-Decoder FT (`~4.06M` params, frozen ViT-B, 6 folds):** `runs/v4_baselines/medsam_decoder_ft/desktop_boxes/{SITE}/` (`116` 3D NIfTIs)
- **Official `nnU-Net v2` 2D (`100 ep`, `nnUNetPlans_6GB`, `bs=8`, 6 folds):**
  - Raw / Preprocessed / Results: `/home/sharath_sachin_s/projects/nnunet_data/{nnUNet_raw,nnUNet_preprocessed,nnUNet_results}/Dataset501_ProstateLOSO/` (`116` validation NIfTIs)
  - Evaluation summary: `runs/v4_baselines/nnunet_2d/summary.json`
- **Adapted-parameter ablation (`dim=16,32,128` vs `64`, `HK` & `BIDMC`):** `runs/v4/v4-001/{HK,BIDMC}/param_ablation/summary.json`
- **3-seed evaluation (`seed=43, 44`, all 6 sites; `42` reused from Desktop):** `runs/mandatory/seeds/{SITE}/seed_{43,44}/summary.json`
- **Exported Desktop 3D NIfTIs (`BMC, I2CVB, RUNMC, UCL` × `B0, B1, B4`):** `runs/mandatory/desktop_predictions/{SITE}/{B0,B1,B4}/` (`276` NIfTIs)
- **Consolidated tables & stats:** `runs/mandatory/consolidated_results.{md,json}`
- **Execution logs:** `runs/logs/`

## 3. Exact Reproduction Commands
```bash
PY=/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python
NNU=/home/sharath_sachin_s/projects/nnunet_env/bin
export SAFE_MEDSAM_MEDSAM_REPO=/home/sharath_sachin_s/projects/MedSAM-TTA/MedSAM
export SAFE_MEDSAM_CHECKPOINT=$SAFE_MEDSAM_MEDSAM_REPO/work_dir/MedSAM/medsam_vit_b.pth
export SAFE_MEDSAM_PROSTATE_CORRECTED_DIR=/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/processed/prostate_corrected
export nnUNet_raw=/home/sharath_sachin_s/projects/nnunet_data/nnUNet_raw
export nnUNet_preprocessed=/home/sharath_sachin_s/projects/nnunet_data/nnUNet_preprocessed
export nnUNet_results=/home/sharath_sachin_s/projects/nnunet_data/nnUNet_results

# 1. MedSAM Mask-Decoder FT (6 LOSO folds)
$PY -u scripts/train_v4_decoder_ft_6site.py --sites HK BIDMC BMC I2CVB RUNMC UCL --epochs 10 --lr 5e-5 --seed 42

# 2. Export Desktop NIfTIs (4 missing sites)
$PY -u scripts/export_desktop_niftis.py --sites BMC I2CVB RUNMC UCL

# 3. Adapted-parameter ablation (HK, BIDMC)
$PY -u scripts/v4_pipeline.py param-ablation --run-id v4-001 --sites HK BIDMC --dims 16 32 128

# 4. 3-seed evaluation (seeds 43, 44; 42 reused from Desktop)
$PY -u scripts/run_mandatory_3seed_desktop.py --sites HK BIDMC BMC I2CVB RUNMC UCL --seeds 43 44 --epochs 10

# 5. Official nnU-Net v2 2D (6 LOSO folds, disclosed 100-epoch / bs=8 6GB config)
$NNU/nnUNetv2_plan_and_preprocess -d 501 -c 2d --verify_dataset_integrity -np 2
for F in 0 1 2 3 4 5; do
  nnUNet_n_proc_DA=2 nnUNet_compile=false $NNU/nnUNetv2_train 501 2d $F -tr nnUNetTrainer_100epochs -p nnUNetPlans_6GB --npz
done
$PY -u scripts/eval_nnunet_loso.py

# 6. Consolidate tables + paired bootstrap/Wilcoxon/Holm-Bonferroni stats
$PY -u scripts/consolidate_mandatory_report.py
```

## 4. Disclosed Protocol Differences & Limitations
1. **`nnU-Net 2D` reduced budget:** `nnUNetTrainer_100epochs` (`batch_size=8` via `nnUNetPlans_6GB`, patch `384×384`), reduced from default `1,000` epochs / `batch_size=22` to fit RTX 3050 6 GB VRAM and the Dec 31 deadline.
2. **MedSAM fine-tuning scope:** Mask decoder only (`~4.06M` trainable params); ViT-B image encoder (`~89.67M`) and prompt encoder (`~6.2K`) remained frozen, reusing cached embeddings.
3. **Matched 3-seed evaluation (`seeds 42, 43, 44`, COMPLETE):**
   - All 3 seeds now share **identical** config (`scripts/run_mandatory_3seed_desktop.py`): `AdamW(lr=1e-4, weight_decay=0.01)`, `epochs=10`, `patience=4`, `perturb_frac=0.20`, all axial slices, global cross-site shuffle, `accum=4`, cached union embeddings (`runs/mandatory/seeds/{SITE}/seed_{42,43,44}/summary.json`).
   - Original Desktop `seed=42` (`weight_decay=1e-4`, `patience=5`, `perturb_frac=0.08`, manifest slices) is preserved **unmodified and separate** in `Desktop/SAFE-MedSAM/` and reported alongside in `consolidated_results.md`.
   - **Note on baseline 3-seed coverage:** `DecoderFT` (`~4.06M` params) and `nnU-Net 2D` (`100 ep`) currently have **`seed=42` only** (1 seed each). Re-running `seeds 43, 44` for baselines is NOT started (requires user approval; see remaining requirements).
4. **Oracle-box MedSAM zero-shot diagnostic (UPPER BOUND ONLY):** `scripts/eval_medsam_oracle_zeroshot.py` (`runs/mandatory/medsam_oracle_zeroshot.json`) achieved **`0.9209` 6-site macro / `0.9227` 116-pt weighted Dice** (`HD95 2.80–3.39 mm`) using ground-truth tight boxes (`padding_px=4`). Never report as label-free performance — confirms localization quality, not ViT-B capacity, dominates the automatic-box error gap.
5. **Weak failure-detection AUROC:** Unseen-site `B8` AUROC averaged `0.5153` across the 5 outer folds (`HK = 0.5331`; `V4 HK = 0.5676`; `V4 BIDMC` honestly fell back with risk gate disabled).
6. **Published baseline ±2% reproduction (BLOCKED):** `Desktop/md4.pdf` specifies *"at least two published baselines reproduced within ±2%"* and cites MedSAM (Ma et al., *Nature Communications* 2024), SAM (2023), and M&Ms (Campello et al., *IEEE TMI* 2021), without specifying prostate target numbers. Both `nnU-Net 2D` and `MedSAM zero-shot` (auto-box + oracle-box diagnostic) are computed, but ±2% verification requires specifying the exact two reference paper tables/protocols.
7. **LOSO vs LOVO:** No scanner-vendor metadata exists (`vendor` and `center` columns in `all_116_volumes.csv` store site codes only); all prostate evaluations are strictly **LOSO** (zero patient/site overlap verified across all `116` patients and `nnU-Net splits_final.json`).
8. **Physical alignment & HD95 audit (PASS):** All `116/116` `nnU-Net` predictions match ground-truth shape (`384×384×Z`), axcodes `('R','A','S')`, voxel zooms (`zoom_diff=0.00000`), and `max_dice_diff_vs_nnunet_internal = 0.000000`. The `7` cases with SimpleITK oblique-affine rounding (`BIDMC_Case04/07`, `I2CVB_Case00/03/18`, `RUNMC_Case15`, `UCL_Case01`) have `rot_diff <= 0.0006` and center-voxel world drift `0.058–0.153 mm` (< 1/3 pixel). `0` undefined/NaN/inf HD95 values across all `116` `nnU-Net` and `116` `DecoderFT` patients.
9. **GitHub readiness:** Not yet initialized as a Git repo (`git init` deferred to user); `.gitignore` blocks all `*.pth`, `*.pt`, `*.nii*`, `data/raw/*`, `data/processed/*`, `runs/logs/`, `runs/**/predictions/`, secrets, and build artifacts. Protected baseline verified: `{'protected_count': 203, 'changed': []}`.
