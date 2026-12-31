# SAFE-MedSAM — Prostate MRI (`prostate-mri`)

**Safety-Aware Label-Free Test-Time Adaptation of MedSAM Across Multi-Site Prostate MRI**

- **Course:** 22AIE213 — Machine Learning Capstone (Amrita Vishwa Vidyapeetham, Chennai Campus)
- **Problem ID:** MD4 | **Team:** 51 | **Author:** S Sharath Sachin S (`CH.SC.U4AIE25071`)
- **Milestone Tag:** `v1.0-prototype`

> **Research Disclaimer:** Academic research prototype only — **not** intended for clinical diagnosis or treatment. No restricted medical images, patient-level metadata, secrets, or large model weights are included in this repository.

---

## 1. Project Overview & Problem Statement

Foundation models such as **MedSAM** (`ViT-B`, `~93.8M` params) achieve strong interactive segmentation when provided with high-quality bounding-box prompts, yet degrade under cross-hospital MRI domain shift and imperfect automatic prompts. **SAFE-MedSAM** studies whether lightweight, **adapter-only** (`70,208` trainable params, `0.0748%` of backbone), **label-free** test-time adaptation (TTA) paired with a source-calibrated **safety gate and exact parameter rollback** can adapt MedSAM to unseen prostate MRI sites without ever accessing target annotations.

## 2. Research Gap & Proposed Methodology

- **Gap:** Standard fine-tuning requires labeled target data and risks overwriting foundation representations; naive entropy-minimization TTA can degrade performance (**negative transfer**) on shift-heavy or poorly localized slices.
- **Proposed Pipeline:**
  1. **Source-only automatic localization (`CoarseProstateUNet`, `128×128`, `~136K` params):** Predicts bounding boxes strictly from unlabeled target slices (`prob_thresh=0.35`, `min_area_128=20`, `pad_px=12`).
  2. **Frozen MedSAM ViT-B + lightweight `ResidualBottleneckAdapter` (`dim=64`, `70,208` trainable params):** ViT-B image encoder and prompt encoder remain strictly frozen during both adapter training and TTA.
  3. **Episodic label-free TTA:** Combines TENT-style entropy minimization (`B2`), prompt-perturbation consistency (`B3`), and both objectives (`B4`), resetting adapter state to exact source weights after each slice.
  4. **Safety gate & exact rollback (`B5` V1 / `B6–B8` V2 / V3–V4 risk estimators):** Evaluates source-calibrated stability/drift indicators and rolls back candidate updates that exceed risk or catastrophe thresholds.

```mermaid
flowchart LR
    A["Unlabeled Target T2w MRI Volume"] --> B["Canonical Orientation & p0.5-99.5 Normalization"]
    B --> C["Source-Only CoarseProstateUNet Locator"]
    C --> D["Predicted Bounding Boxes (label-free)"]
    B --> E["Frozen MedSAM ViT-B Image Encoder"]
    D --> F["ResidualBottleneckAdapter (70,208 params)"]
    E --> F
    F --> G["Episodic TTA (Entropy + Prompt Consistency)"]
    G --> H{"Source-Calibrated Safety Gate"}
    H -- "Accept" --> I["Adapted 3D Mask"]
    H -- "Rollback" --> J["Exact Source-Adapter 3D Mask"]
```

## 3. Repository Structure & Research Versions

| Path | Description |
|---|---|
| `src/` | Core models (`medsam_loader`, `adapters`, `box_locator`), TTA (`adaptation`), safety gates (`safety`), preprocessing, evaluation, and isolated V3/V4 pipelines (`src/v3/`, `src/v4/`). |
| `scripts/` | Training, embedding caching, baseline (`nnU-Net v2`, `DecoderFT`), ablation, 3-seed, oracle-box diagnostic, external blind-test, and statistical analysis scripts. |
| `backend/`, `app/`, `frontend/` | FastAPI workstation backend, prototype UI, and React/Vite frontend (no `node_modules`/`dist`). |
| `configs/` | YAML/JSON configs including `calibration_v2_{HK,BIDMC}.json`, `paths.py`, and `configs/nnunet/nnUNetPlans_6GB.json`. |
| `tests/` | Unit and integration tests covering adapter gradients, rollback integrity, leakage checks, and API compatibility. |
| `v1_v2_benchmark/` | Sealed V1/V2 all-6-site reports, SHA-256 reference manifests, aggregate CSV/JSON metrics, and aggregate plots (no patient MRI overlays). |
| `runs/mandatory/` | Consolidated 6-site results (`consolidated_results.{md,json}`), matched 3-seed summaries, oracle-box diagnostic JSON, and environment freezes. |
| `runs/v3/`, `runs/v4/`, `runs/v4_baselines/` | V3 (`v3-003`) & V4 (`v4-001`) pilot JSON summaries, parameter ablations, `DecoderFT`, and `nnU-Net 2D` evaluation summaries. |
| `runs/external_blind_test/` | Provenance, metadata, metrics, and visual comparison (`CC-BY` Prostate158 test case `001`; raw NIfTI excluded). |
| `CHECKPOINT_MANIFEST.{md,json}` | SHA-256 hashes, sizes, local paths, and reproduction commands for all **93** local checkpoints (weights excluded from Git). |
| `EXCLUSIONS.json` | Explicit record of excluded data/binary/private categories and reasons. |

**Version Roles:**
- **V1/V2 (Frozen Benchmark):** `B0–B8` across all 6 sites (`v1_v2_benchmark/`); `HK` is exploratory, `BIDMC/BMC/I2CVB/RUNMC/UCL` are outer LOSO folds.
- **V3 (`v3-003`):** Isolated source-only pipeline with sealed image-only predictions, provenance sidecars, and separate post-hoc evaluation (`HK`, `BIDMC`).
- **V4 (`v4-001`):** Targeted fixes (locator calibration, robust prompt training, risk estimator audit), adapted-parameter ablation (`dim=16,32,64,128`), and missing baselines (`DecoderFT`, `nnU-Net v2 2D`).
- **Mandatory 3-Seed:** Matched identical-config runs for `seeds 42, 43, 44` across all 6 sites (`runs/mandatory/seeds/`).

## 4. Datasets & Official Access Links

All training/validation experiments use **6 public prostate T2w MRI sites** (`116` patients, `3,887` axial slices, `1,867` foreground slices) strictly under **Leave-One-Site-Out (LOSO)** splits:
- **Multi-site harmonized SAML collection** (`HK:12, BIDMC:12, BMC:30, I2CVB:19, RUNMC:30, UCL:13`): [liuquande/SAML](https://github.com/liuquande/SAML) (derived from [PROMISE12](https://promise12.grand-challenge.org/), [NCI-ISBI 2013 / TCIA](https://www.cancerimagingarchive.net/), and [I2CVB](https://i2cvb.github.io/)).
  - *Note:* Scanner manufacturer metadata is absent in the CSV (`vendor`/`center` store site codes only); results are strictly **LOSO**, **not** Leave-One-Vendor-Out (LOVO).
- **External Blind Test (disjoint hospital, zero overlap verified):** [Prostate158 test set on Zenodo (`10.5281/zenodo.6592345`)](https://zenodo.org/records/6592345), Charité – Universitätsmedizin Berlin. First alphabetical case (`test/001`) tested strictly without cherry-picking (`0` SHA-256 collisions against all 116 SAML volumes).

## 5. Environment & Installation

Tested on **Ubuntu WSL2**, **NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)**, `7.4 GiB` WSL RAM (`16 GiB` host).

- **Main environment (`medsam_env`):** Python `3.11.18`, PyTorch `2.15.0+cu132`, CUDA `13.2`. Exact freeze: [`runs/mandatory/env/medsam_env_freeze.txt`](runs/mandatory/env/medsam_env_freeze.txt). Summary deps: [`requirements.txt`](requirements.txt).
- **Isolated `nnU-Net v2` environment (`nnunet_env`):** `nnunetv2==2.9.2`. Exact freeze: [`runs/mandatory/env/nnunet_env_freeze.txt`](runs/mandatory/env/nnunet_env_freeze.txt).
- **Foundation weights:** Download `medsam_vit_b.pth` (`375,049,145` bytes, SHA-256 `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`) from [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM).
- **Path configuration:** Override paths via `SAFE_MEDSAM_*` env vars or gitignored `configs/local_paths.json` (see `configs/paths.py`).

## 6. Key Commands

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full environment variables and step-by-step commands:

```bash
# Prototype workstation (WSL backend + Windows frontend)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
cd frontend && npm.cmd run dev

# Core LOSO & baseline pipelines
python scripts/train_prostate_adapter.py --target-site HK --epochs 12 --lr 1e-4 --grad-accum 4
python scripts/run_mandatory_3seed_desktop.py --sites HK BIDMC BMC I2CVB RUNMC UCL --seeds 42 43 44 --epochs 10
python scripts/train_v4_decoder_ft_6site.py --sites HK BIDMC BMC I2CVB RUNMC UCL --epochs 10 --lr 5e-5 --seed 42
python scripts/v4_pipeline.py param-ablation --run-id v4-001 --sites HK BIDMC --dims 16 32 128
nnUNetv2_train 501 2d <FOLD> -tr nnUNetTrainer_100epochs -p nnUNetPlans_6GB --npz
python scripts/eval_nnunet_loso.py
python scripts/eval_medsam_oracle_zeroshot.py
python scripts/consolidate_mandatory_report.py

# External blind test (strictly two-phase: label-free inference then post-hoc eval)
python scripts/run_external_blind_test.py --image <t2.nii.gz> --mask <mask.nii.gz> --case-id prostate158_test_001 --device cpu
```

## 7. Experimental Results

### A. Automatic Six-Site LOSO Comparison (Mean 3D Dice / HD95 mm — **Label-Free Boxes**)

| Site | Role | `B0` Zero-Shot | `B1` Adapter | `B2` TENT | `B3` Cons. | `B4` Comb. | `B8` V2 Gate | `B8 AUROC` | `DecoderFT` (~4.06M) | `nnU-Net 2D` (100 ep) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HK | exploratory | 0.7564 / 14.6 | 0.7661 / 14.3 | 0.7703 / 14.1 | 0.7676 / 13.7 | 0.7694 / 14.1 | 0.7694 / 14.1 | 0.5331 | 0.7934 / 13.0 | 0.8397 / 10.0 |
| BIDMC | outer LOSO | 0.5908 / 15.3 | 0.6360 / 15.1 | 0.6300 / 15.1 | 0.6166 / 15.3 | 0.6299 / 15.1 | 0.6314 / 15.0 | 0.5534 | 0.6657 / 12.1 | 0.7362 / 23.6 |
| BMC | outer LOSO | 0.6464 / 36.5 | 0.6450 / 36.4 | 0.6475 / 36.1 | 0.6592 / 36.0 | 0.6500 / 36.1 | 0.6507 / 36.1 | 0.6092 | 0.7190 / 23.4 | 0.8448 / 12.9 |
| I2CVB | outer LOSO | 0.4480 / 40.4 | 0.4421 / 40.9 | 0.4440 / 40.6 | 0.4517 / 40.4 | 0.4442 / 40.5 | 0.4441 / 40.6 | 0.4087 | 0.4897 / 36.7 | 0.7653 / 17.8 |
| RUNMC | outer LOSO | 0.7286 / 32.4 | 0.7060 / 31.1 | 0.7204 / 30.6 | 0.7266 / 28.8 | 0.7221 / 30.2 | 0.7219 / 30.2 | 0.5879 | 0.7633 / 21.4 | 0.8945 / 7.3 |
| UCL | outer LOSO | 0.5706 / 45.2 | 0.6017 / 46.5 | 0.6096 / 44.9 | 0.6051 / 44.3 | 0.6124 / 45.0 | 0.6102 / 45.1 | 0.4171 | 0.7145 / 40.7 | 0.8700 / 7.4 |

*Disclosures:* `nnU-Net 2D` uses `100` epochs / `batch_size=8` (`nnUNetPlans_6GB`, reduced from default `1,000` ep / `bs=22` to fit 6 GB VRAM; 6-site macro Dice `0.8251`, 116-pt weighted `0.8357`). `DecoderFT` tunes the mask decoder only (`~4.06M` params, frozen ViT-B; 6-site macro Dice `0.6909`). **The safety gate (`B8`) does NOT reliably prevent negative transfer across unseen sites** (mean outer-site AUROC `0.5153`; `B8 - B4 = +0.0000`, `p=0.895` n.s. on V1/V2).

### B. Diagnostic Only: Oracle-Box MedSAM Zero-Shot Upper Bound (**NOT Label-Free**)

Using ground-truth tight boxes (`padding_px=4`, zero training), MedSAM ViT-B achieved **6-site macro Dice `0.9209`** and **116-pt weighted Dice `0.9227`** (`weighted HD95 = 3.02 mm`: `HK=0.9142`, `BIDMC=0.9174`, `BMC=0.9202`, `I2CVB=0.9175`, `RUNMC=0.9344`, `UCL=0.9219`). This diagnostic confirms that **automatic localization — not ViT-B segmentation capacity — dominates the gap** between automatic (`~0.62–0.65`) and oracle (`~0.92`) Dice.

### C. Matched Three-Seed Results (`seeds 42, 43, 44`, Identical Config, Desktop Boxes)

| Site | `B1` Mean ± SD | `B4` Mean ± SD | `B4 - B1` Mean ± SD |
|---|---:|---:|---:|
| HK | 0.7980 ± 0.0010 | 0.7955 ± 0.0034 | -0.0025 ± 0.0033 |
| BIDMC | 0.6334 ± 0.0034 | 0.6140 ± 0.0053 | -0.0193 ± 0.0023 |
| BMC | 0.7216 ± 0.0040 | 0.7265 ± 0.0041 | +0.0049 ± 0.0011 |
| I2CVB | 0.5381 ± 0.0194 | 0.5235 ± 0.0195 | -0.0147 ± 0.0055 |
| RUNMC | 0.7810 ± 0.0185 | 0.7868 ± 0.0148 | +0.0058 ± 0.0038 |
| UCL | 0.7110 ± 0.0052 | 0.7020 ± 0.0055 | -0.0090 ± 0.0031 |

Across `n=116` patients (10,000 bootstrap), matched 3-seed average `B4 - B1 = -0.0029` (`95% CI [-0.0061, +0.0003]`, Wilcoxon Holm `p=0.4705`, n.s.).

### D. External Blind Test (`prostate158_test_001`, Charité Berlin — `n=1`, HK Fold-0 Models)

| Method | 3D Dice | IoU | HD95 (mm) | Precision | Recall | CPU Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `B0` MedSAM zero-shot | 0.6631 | 0.4960 | 10.238 | 0.7551 | 0.5911 | 192.07 |
| `B1` Adapter (no TTA) | **0.6735** | **0.5078** | 10.346 | 0.7350 | **0.6215** | 191.93 |
| `B4` Adapter + TTA | 0.6668 | 0.5002 | 10.619 | 0.7348 | 0.6104 | 214.97 |
| `B8` SAFE-MedSAM | 0.6679 | 0.5014 | 10.540 | 0.7328 | 0.6136 | 215.00 |
| `nnU-Net v2 2D` (fold 0) | 0.5999 | 0.4285 | 10.611 | **0.9639** | 0.4354 | **24.73** |

- Automatic locator: `12/17` slices detected (`recall=0.7059`, `precision=1.0000`, `box IoU=0.5677`, `volume FG coverage=0.7186`).
- `B8` safety gate: `9` accepted, `3` rolled back (`z=12` prevented `-0.0186`, `z=16` `-0.0003`, `z=14` missed `+0.0136`; accepted regressions on `z=6, 10`).
- Mid-gland `z=11` reached `0.951` (`B1`) / `0.949` (`B4`/`B8`) vs `0.879` (`nnU-Net 2D`), while missed base `z=17` and clipped apex `z=5` dominated total 3D error. Note: timings reflect CPU-only execution (`OMP_NUM_THREADS=2`, `0 MiB` VRAM).

![External Blind Test Comparison](runs/external_blind_test/visual_comparison.png)

## 8. Limitations & Pending Requirements

1. **Localization bottleneck:** Coarse `128×128` 2D locator misses apex/base slices (`~70.6%` recall on external blind test; `~45.6%` on `V4 BIDMC`), severely capping downstream MedSAM Dice relative to the `0.9209` oracle upper bound.
2. **Weak failure detection:** Current `B8` (`adapter_l2_drift`) and `V4 HK` (`AUROC 0.5676`) risk estimators do not reliably separate harmful from beneficial updates across unseen scanners.
3. **TTA sensitivity:** Matched 3-seed `B4 - B1` is slightly negative (`-0.0029`, n.s.) and site-dependent (positive on `BMC/RUNMC`, negative on `BIDMC/I2CVB/UCL`).
4. **LOSO vs LOVO:** Genuine scanner manufacturer metadata is unavailable for the SAML sites.
5. **Baseline 3-seed coverage:** `DecoderFT` and `nnU-Net 2D` currently have `seed=42` only.
6. **Published baseline ±2% reproduction:** Exact target table/protocol numbers from two reference papers remain unspecified in `md4.pdf`.
7. **Reduced `nnU-Net` budget:** Trained for `100` epochs (`bs=8`) rather than default `1,000` epochs.

## 9. Future Improvement Roadmap

- Upgrade prostate localization (higher-res 2.5D/3D ROI detector + slice-continuity recovery) to close the `0.62–0.67 → 0.92` gap.
- Replace single-feature drift gating with calibrated, cross-site-validated uncertainty/shape-prior risk estimation.
- Complete baseline 3-seed coverage (`DecoderFT`, `nnU-Net`) and formally verify ±2% published baseline targets.
- Evaluate multi-case external cohorts (`Prostate158` full test set) on GPU for statistically powered external validation.

## 10. Checkpoints & Reproducibility

See [`CHECKPOINT_MANIFEST.md`](CHECKPOINT_MANIFEST.md) (`CHECKPOINT_MANIFEST.json`) for SHA-256 digests and restoration instructions for all **93** local checkpoints, and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the complete reproduction protocol.
