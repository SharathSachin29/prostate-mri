# FROZEN_OUTER_FOLD_PROTOCOL.md — Pre-Registered 5-Fold Outer LOVO Protocol

**Frozen Date:** 2026-12-22 *(written prior to training or evaluating any of the 5 remaining outer folds: `BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`)*  
**Project:** SAFE-MedSAM (`22AIE213`, Problem ID `MD4`, Team `51`)  
**Scope:** Multi-site SAML prostate MRI (`116` patients across `6` sites; `HK` already evaluated exploratorily and reported separately).

> **Important Disclosure (Exploratory vs. Semi-Independent Evaluation):**  
> - `HK` (`12` patients) was extensively inspected during V1/V2 development and is reported **separately as exploratory**.  
> - The remaining `5` sites (`BIDMC`: 12, `BMC`: 30, `I2CVB`: 19, `RUNMC`: 30, `UCL`: 13; total `104` patients) **contributed source data during `HK` development** (architecture, hyperparameters, and safety-gate design). Therefore, they are **independent per fold** (each fold trains from scratch without its held-out site), but must **not** be described as completely untouched external datasets.

---

## 1. Method Definitions (`B0`–`B8`)

All methods operate on frozen `MedSAM ViT-B` (`93,735,472` params; `medsam_vit_b.pth` unmodified) with identical per-slice `source_predicted` bounding-box prompts from the fold's **own** source-only `CoarseProstateUNet`:

| ID | Method | Trainable Params | Gate / Calibration Design |
| :--- | :--- | :---: | :--- |
| **B0** | Pretrained MedSAM Zero-Shot | `0` | None (frozen identity adapter) |
| **B1** | Source-Trained Residual Adapter | `70,208` (`0.0748%`) | None (no TTA) |
| **B2** | Entropy-Only Episodic TTA | `70,208` | None (`lambda_entropy=1.0, lambda_consistency=0.0`) |
| **B3** | Prompt-Consistency-Only Episodic TTA | `70,208` | None (`lambda_entropy=0.0, lambda_consistency=1.0`) |
| **B4** | Combined Episodic TTA (Ungated) | `70,208` | None (`lambda_entropy=1.0, lambda_consistency=1.0`) |
| **B5** | SAFE-MedSAM V1 (Legacy Reference) | `70,208` | V1 conjunctive 5-rule `AND` gate (`q=0.90`), calibrated on first `60` perturbed `source_val` rows of that fold |
| **B6** | Corrected Calibration + V1 Gate | `70,208` | V1 conjunctive 5-rule `AND` gate (`q=0.90`), calibrated on **ALL** balanced `source_predicted` `source_val` slices of that fold |
| **B7** | Hard Catastrophe Guards Only | `70,208` | Non-finite output/loss, invalid params, context-aware empty/area collapse (`< 0.15x`), extreme expansion (`> 3.0x` or `> 0.85` fg ratio), extreme drift (`max(0.35, 1.5 * q99_drift)`) |
| **B8** | **SAFE-MedSAM V2 (Frozen Design)** | `70,208` | **`B7` guards + `B8_drift_cov90`** (single-feature balanced standardized `adapter_l2_drift` at patient/site-balanced `q=0.90` threshold), independently calibrated on that fold's own `source_val` |

---

## 2. Independent Per-Fold Splitting & Isolation

Each outer fold `S in {BIDMC, BMC, I2CVB, RUNMC, UCL}` uses its pre-generated stratified patient-level manifest under `data/splits/prostate/lovo_{S}/`:
- `target_test`: **100% of site `S`** (excluded completely from box-locator training, adapter training, and safety calibration).
- `source_train`: ~85% of patients from each of the remaining 5 sites (`seed = 42`).
- `source_val`: ~15% of patients from each of the remaining 5 sites (`min 1` patient/site, `seed = 42`).
- Hard assertions enforced before every training & calibration step:
  - `assert_no_patient_or_vendor_leakage(splits, held_out_vendor=S)`
  - `assert_target_excluded(cal_records, held_out_target_site=S)`
  - Target evaluation dataset initialized with `include_mask=False`. Target NIfTI masks are loaded **only** after all predictions finish.

---

## 3. Architecture & Frozen Hyperparameters

- **Backbone:** `MedSAM ViT-B` (frozen, `requires_grad=False`, `medsam_vit_b.pth` SHA256 verified unchanged).
- **Adapter:** `ResidualBottleneckAdapter(in_channels=256, bottleneck_dim=64)` operating on `(B, 256, 64, 64)` embeddings, zero-initialized residual output projection (`70,208` trainable params).
- **Fold-Specific Box Locator (`CoarseProstateUNet`, `base_ch=16`):**
  - Trained strictly on that fold's `source_train` / `source_val` (`12` epochs, `lr=1e-3`, `AdamW`, `Dice+BCE`, `batch_size=32`, `seed=42`).
  - Saved independently to `checkpoints/box_locator_{S}.pth`.
  - Prompts generated with `prob_thresh=0.35`, `min_area_128=20`, `pad_px=12`.
- **Fold-Specific Source Adapter Training:**
  - `bottleneck_dim=64`, `epochs=12`, `lr=1e-4`, `weight_decay=1e-4`, `AdamW`, `Dice+BCE` (`1:1`), `batch_size=1`, `grad_accum_steps=4`, `max_grad_norm=1.0`, `use_amp=True`, `patience=5`, `seed=42`.
  - Train prompt mode: `perturbed` (`perturb_frac=0.08`); Val prompt mode: `perturbed` (`perturb_frac=0.05`, `seed=1042`).
  - Saved independently to `checkpoints/prostate_{S}/adapter_best.pth` (top-level `checkpoints/adapter_best.pth` preserved for `HK` demo).
- **Episodic Label-Free TTA:**
  - `num_steps=3`, `lr=5e-4`, `weight_decay=0.0`, `AdamW`, `num_box_perturbations=2`, `max_shift_frac=0.05`, `max_scale_frac=0.05`, `max_grad_norm=1.0`, `episodic=True`, `seed=42`.
  - Reset both adapter parameters and optimizer state to the fold's source-trained state before every independent slice.
- **Frozen Embeddings:** Reused from `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/embeddings/prostate/{SITE}/{PID}_z{Z:03d}.pt` (backbone is strictly frozen and deterministic; any slice predicted positive by a fold's new box locator that isn't already cached is encoded on the fly using `amp float16` or cached without altering existing `.pt` files).

---

## 4. Harm Definitions & Pre-Registered Endpoints

- **Material harm threshold (`harm_threshold`):** `0.005` Dice drop (`cand_dice < pre_dice - 0.005` for slice-level candidate harm; `patient_dice < B1_dice - 0.005` for patient-level material degradation).
- **Any negative transfer threshold:** `0.0` (`< B1_dice` / `< pre_dice`).
- **Candidate harm detection (`AUROC`, `AUPRC`):** Computed **before rollback** comparing each method's candidate risk score (higher = riskier) against `cand_dice < pre_dice - 0.005` (and also `< 0.0`).
- **Primary Comparison:** **`B8` vs `B4`** (3D volume Dice paired difference across the `5` outer folds, `n = 104` patients) — evaluates the added value of the frozen `B8` safety gate over ungated combined TTA.
- **Secondary Comparisons:** `B8` vs `B0`, `B1`, `B2`, `B5`, `B6`, `B7`.
- **Aggregations:**
  - Per-site summary tables (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`, plus `HK` separated as exploratory)
  - Site-macro average (`equal weight 1/5` per site across the 5 outer folds)
  - Patient-weighted average (`n = 104` patients across the 5 outer folds)
  - Combined 6-site reference (explicitly flagging `HK` as exploratory)
  - Paired 10,000-resample bootstrap 95% CIs, paired t-test, and Wilcoxon signed-rank test (also stratified by site to account for clustering/heterogeneity).

---

## 5. Dataset Inclusion & Harmonization Rules

- All `116` validated patients in `prostate_corrected/` (incl. all `31/31` visually verified affine-corrected cases) are **retained**; no difficult cases may be excluded post-hoc due to low scores.
- Whole-prostate binary harmonization: `mask > 0` across all 6 sites.
- **`RUNMC_Case16`** (`312.94 mL` valid severe BPH with slight Z-FOV clipping) and **`RUNMC_Case08`** (`131.50 mL` BPH, slight Z-FOV clipping) are retained in primary `RUNMC` evaluation; a secondary sensitivity note without Z-FOV-clipped cases may be reported alongside (not replacing) primary results.
- **`RUNMC_Case18`** (`[0, 2]` labels only; `L1` absent) is retained for whole-prostate `mask > 0` evaluation.

---

## 6. Failure-Handling & Resumability

- Each fold writes progress state (`results/outer_folds/fold_{S}/fold_status.json`) and checkpoints atomically.
- If interrupted, re-running `scripts/run_outer_lovo_folds.py --sites ...` resumes safely from existing fold artifacts without overwriting completed folds or the preserved `HK` prototype.
- Any leakage assertion failure, NaN training collapse, storage shortage (`< 10 GB` physical free), or persistent CUDA OOM stops execution immediately for inspection.
