# SOURCE_VALIDATION_CALIBRATION_REPORT.md — SAFE-MedSAM V2 Source-Only Calibration & LOSO Internal Validation

**Date:** 2026-12-21  
**Calibration Version:** `safe_medsam_v2.0` (`configs/calibration_v2_HK.json`)  
**Source Manifest:** `data/splits/prostate/lovo_HK/source_val_slices.csv`  
**Strict Target Exclusion:** Verified by hard assertion (`assert_target_excluded(..., "HK")`). **Zero `HK` scans, boxes, or labels touched calibration, feature screening, or model selection.**

---

## 1. Fixed Calibration Coverage (`source_val`)

| Protocol | `n_slices` | `n_patients` | `n_sites` | Per-Site Slices (`Patients`) | Weighting |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **V1 (Previous Buggy Window)** | `60` | `3` | `2` | `BIDMC`: 45 (2), `BMC`: 15 (1), `I2CVB`: **0**, `RUNMC`: **0**, `UCL`: **0** | Unweighted slice-level |
| **V2 Primary (`source_predicted`)** | **`259`** | **`15`** | **`5`** | `BIDMC`: 42 (2), `BMC`: 46 (4), `I2CVB`: 83 (3), `RUNMC`: 58 (4), `UCL`: 30 (2) | **Patient- & site-balanced** (`1/5` per site) |
| **V2 Separate (`perturbed_oracle`)** | **`270`** | **`15`** | **`5`** | `BIDMC`: 45 (2), `BMC`: 48 (4), `I2CVB`: 84 (3), `RUNMC`: 60 (4), `UCL`: 33 (2) | **Patient- & site-balanced** (`1/5` per site) |

Patient slice counts ranged from **`9`** (`RUNMC_Case06`) to **`32`** (`I2CVB_Case09`). Under `compute_balanced_sample_weights`, every site contributes exactly `0.20` total weight and every patient within a site contributes equal weight, eliminating high-slice-count bias.

---

## 2. Candidate Feature Validation (`source_predicted`, `n = 259` Slices, `15` Patients)

Using **patient-clustered bootstrap (`2,000` resamples)** for correlation CIs against candidate Dice gain (`cand_dice - pre_dice`) and **per-site AUROC** predicting material harm (`cand_gain < -0.005`, `68/259` positive slices):

| Candidate Feature | Clustered Pearson `r` (95% CI) | Clustered Spearman `rho` (95% CI) | AUROC `< 0` | AUROC `< -0.005` | AUPRC `< -0.005` | Per-Site AUROC `< -0.005` (`BIDMC/BMC/I2CVB/RUNMC/UCL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`entropy_delta`** | `-0.2003 [-0.436, +0.050]` | `-0.1383 [-0.431, +0.115]` | **`0.5756`** | `0.5216` | **`0.3326`** | `0.175 / 0.627 / 0.714 / 0.474 / 0.500` |
| **`adapter_l2_drift`** | `-0.1543 [-0.347, +0.047]` | `-0.1798 [-0.361, +0.026]` | **`0.5715`** | `0.4968` | `0.2498` | `0.573 / 0.492 / 0.386 / 0.646 / 0.420` |
| `locator_mean_prob` | `-0.0899 [-0.391, +0.223]` | `-0.2026 [-0.417, +0.046]` | `0.5850` | `0.5470` | `0.2857` | `0.761 / 0.695 / 0.340 / 0.458 / 0.815` |
| `box_area_ratio` | `-0.1249 [-0.353, +0.161]` | `-0.1800 [-0.370, +0.092]` | `0.5744` | `0.5415` | `0.2973` | `0.773 / 0.550 / 0.366 / 0.531 / 0.703` |
| `consistency_delta` | `-0.0976 [-0.379, +0.081]` | `-0.0833 [-0.256, +0.063]` | `0.5390` | `0.4992` | `0.2694` | `0.314 / 0.618 / 0.576 / 0.460 / 0.485` |
| `post_prompt_consistency_l2` | `+0.0271 [-0.121, +0.239]` | `+0.0439 [-0.154, +0.273]` | `0.4608` | `0.5113` | `0.2967` | `0.803 / 0.431 / 0.394 / 0.542 / 0.560` |
| `pre_prompt_consistency_l2` | `+0.0908 [-0.095, +0.395]` | `+0.0938 [-0.071, +0.298]` | `0.4498` | `0.5032` | `0.2944` | `0.733 / 0.380 / 0.401 / 0.513 / 0.485` |
| `post_entropy` | `+0.1270 [-0.049, +0.349]` | `+0.1120 [-0.095, +0.382]` | `0.4195` | `0.4556` | `0.2478` | `0.674 / 0.450 / 0.264 / 0.467 / 0.590` |
| `pre_entropy` | `+0.1902 [-0.048, +0.427]` | `+0.1360 [-0.106, +0.427]` | `0.4213` | `0.4726` | `0.2550` | `0.795 / 0.394 / 0.271 / 0.510 / 0.515` |
| `relative_fg_change` | `+0.3411 [-0.074, +0.658]` | `+0.3416 [+0.044, +0.584]` | **`0.3891`** | `0.5197` | `0.2724` | `0.462 / 0.478 / 0.690 / 0.345 / 0.475` |
| `prediction_disagreement` | `+0.3114 [-0.121, +0.663]` | `+0.3817 [+0.097, +0.597]` | **`0.3631`** | `0.4908` | `0.2646` | `0.380 / 0.457 / 0.658 / 0.363 / 0.345` |

### Key Scientific Observations (Source-Only)
1. **Every single patient-clustered CI crosses zero on `source_predicted` boxes** for `entropy_delta` and `adapter_l2_drift`, demonstrating **substantial cross-site heterogeneity** (`BIDMC` `entropy_delta` AUROC `0.175` vs `I2CVB` `0.714`).
2. Conversely, **`relative_fg_change` and `prediction_disagreement` (the two pillars of V1 `B5`)** have **statistically positive Spearman correlations with Dice *gain*** (`+0.342 [+0.044, +0.584]` and `+0.382 [+0.097, +0.597]`!) and **inverted AUROCs (`0.389` / `0.363`)** for predicting any negative transfer (`< 0`)! This **independently confirms on source data alone** (without touching `HK`!) why V1's conjunctive area+stability gate systematically discarded beneficial updates!
3. Under the separate **`perturbed_oracle`** protocol (`n=270`), `entropy_delta` shows a tighter patient-clustered correlation (`r = -0.2476`, `95% CI [-0.3434, -0.1860]`, `rho = -0.2525`).

---

## 3. Out-of-Fold Leave-One-Source-Site-Out (LOSO) Comparison (`source_predicted`)

All candidate gates and thresholds were fit on `4` source sites and evaluated strictly out-of-fold on the `5th` source site (`259` slices across `15` patients; zero patient overlap; candidate baseline mean slice gain = **`+0.00875`**, candidate neg. transfer `< 0` = `38.22%`):

| Candidate Gate | Accept Rate (Micro) | Rollback (Micro / Macro) | Final Slice Gain (`vs +0.00875`) | False Reject Ben. (`<0 / mat`) | False Accept Harm (`<0 / mat`) | Final Neg. Tr. (`<0`) | AUROC / AUPRC (`<0`) | AUROC / AUPRC (`<-0.005`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B6_balanced_q90`** | `64.1%` | `35.9% / 35.5%` | `+0.00389` | `36.9% / 34.9%` | `65.7% / 69.1%` | `25.1%` | `0.3756 / 0.3202` | `0.5115 / 0.2706` |
| `B6_balanced_q95` | `80.7%` | `19.3% / 18.1%` | `+0.00554` | `19.4% / 16.7%` | `80.8% / 89.7%` | `30.9%` | `0.3756 / 0.3202` | `0.5115 / 0.2706` |
| **`B7_catastrophe_only`** | **`100.0%`** | **`0.0% / 0.0%`** | **`+0.00875`** | **`0.0% / 0.0%`** | `100.0% / 100.0%` | `38.2%` | `0.5715 / 0.4633` | `0.4968 / 0.2498` |
| `B8_ent_delta_cov90` | `90.3%` | `9.7% / 10.0%` | `+0.00844` | `8.8% / 10.3%` | `88.9% / 86.8%` | `34.0%` | `0.5818 / 0.4781` | **`0.5238 / 0.3320`** |
| `B8_ent_delta_cov85` | `87.6%` | `12.4% / 13.4%` | `+0.00805` | `11.3% / 13.5%` | `85.9% / 85.3%` | `32.8%` | `0.5818 / 0.4781` | `0.5238 / 0.3320` |
| `B8_ent_delta_cov80` | `82.6%` | `17.4% / 17.8%` | `+0.00789` | `15.0% / 16.7%` | `78.8% / 79.4%` | `30.1%` | `0.5818 / 0.4781` | `0.5238 / 0.3320` |
| **`B8_drift_cov90` *(frozen)*** | `87.6%` | `12.4% / 9.6%` | **`+0.00864`** | `10.0% / 6.4%` | `83.8% / 91.2%` | `32.1%` | `0.5746 / 0.4707` | `0.4992 / 0.2507` |
| `B8_cons_delta_cov90` | `90.0%` | `10.0% / 9.5%` | `+0.00825` | `10.6% / 10.3%` | `90.9% / 89.7%` | `34.8%` | `0.5420 / 0.4068` | `0.4974 / 0.2693` |
| `B8_disagree_cov90` | `90.7%` | `9.3% / 11.5%` | `+0.00526` | `11.3% / 14.3%` | `93.9% / 91.2%` | `35.9%` | `0.3665 / 0.3156` | `0.4924 / 0.2633` |
| `B8_eq_ent_drift_cov90` | `86.9%` | `13.1% / 9.2%` | **`+0.00864`** | `8.8% / 4.8%` | `79.8% / 92.7%` | `30.5%` | **`0.5903 / 0.4842`** | `0.4902 / 0.2454` |
| `B8_eq_ent_drift_cov85` | `81.9%` | `18.1% / 13.3%` | `+0.00855` | `13.8% / 8.7%` | `74.8% / 86.8%` | `28.6%` | `0.5903 / 0.4842` | `0.4902 / 0.2454` |
| `B8_logreg_l2_cov90` | `83.0%` | `17.0% / 11.9%` | `+0.00734` | `16.3% / 13.5%` | `81.8% / 91.2%` | `31.3%` | `0.4711 / 0.3968` | `0.3685 / 0.2290` |
| `B8_logreg_l2_cov85` | `80.3%` | `19.7% / 15.0%` | `+0.00709` | `18.1% / 15.9%` | `77.8% / 88.2%` | `29.7%` | `0.4711 / 0.3968` | `0.3685 / 0.2290` |

---

## 4. Frozen Pre-Registration Decision (Before Evaluating `HK`)

1. **Multi-feature supervised risk model (`logreg_l2`) rejected:** Severely overfits `n = 15` patients (`OOF AUROC = 0.3685`), confirming high-capacity risk learning is statistically unwarranted at this cohort size.
2. **V1 conjunctive gate (`B6_balanced_q90` / `q95`) rejected:** Fixing calibration coverage alone does **not** rescue the conjunctive `AND` design — `B6_balanced_q90` destroys `55.5%` of source slice gain (`+0.00875 -> +0.00389`).
3. **Frozen `B8` configuration (`configs/calibration_v2_HK.json`):** Pre-specified selection rule (highest OOF `final_mean_slice_gain` among `B8_*`, tie-break by `AUROC_005`) selected **`B8_drift_cov90`** (single-feature `adapter_l2_drift`, balanced `mean = 0.29887`, `std = 0.00695`, `threshold_z = 1.3461`, plus `B7` catastrophe guards with `max_adapter_drift = 0.4756`).
4. **Honest caveat recorded prior to `HK` evaluation:** Source-only discrimination across all `B8` candidates is **weak** (`AUROC_005` `0.49–0.52`, `AUROC_<0` `0.57–0.59`). **`B7_catastrophe_only`** retained `100%` of candidate slice gain (`+0.00875`).
