# SAFETY_GATE_DIAGNOSTIC_REPORT.md — Rigorous Diagnostic Audit of HK SAFE-MedSAM

**Date:** 2026-12-21  
**Scope:** Read-only diagnostic investigation of the existing `HK` held-out prostate MRI prototype (`B0`–`B5`, label-free `source_predicted` prompt protocol).  
**Integrity Guarantee:** No models were retrained, no other LOVO folds were executed, and no existing checkpoints, benchmark JSON/CSV files, frontend files, or backend files were modified.  
**Statistical Caveat:** All `HK` analyses below are **exploratory post-hoc diagnostics** on `n = 12` unseen patients and must **not** be used to tune thresholds or select hyperparameters on `HK` labels.

---

## Executive Summary

The existing implementation of **exact rollback, episodic state isolation, and AUROC math is bug-free**: our read-only GPU replay reproduced the published `HK` 3D Dice means (`B0: 0.7564`, `B1: 0.7661`, `B2: 0.7703`, `B3: 0.7675`, `B4: 0.7694`, `B5: 0.7658`), verified `0.0` max parameter error across all `41/41` rollbacks and `324/324` episodic resets, and confirmed MedSAM has `0` BatchNorm and `0` Dropout layers.

Instead, **`B5`'s underperformance (`0.7658` vs `B4: 0.7694`, `B2: 0.7703`, `B1: 0.7661`) is caused by five concrete calibration and gate-design defects**:
1. **Truncated source-validation calibration window (Bug):** `max_cases=60` in `scripts/eval_prostate.py` took only the **first 60 sequential rows** of `source_val_slices.csv` — just **3 patients from 2 sites** (`BIDMC_Case06`, `BIDMC_Case08`, `BMC_Case03`), completely omitting `I2CVB`, `RUNMC`, and `UCL`.
2. **Conjunctive quantile compounding (Design Defect):** Combining 5 independent `q = 0.90` / `q = 0.10` rules via logical `AND` rejects **`32.6%–34.4%` of clean in-distribution `source_val` slices itself** (theoretical independent ceiling `1 - 0.90^5 = 40.95%`).
3. **Prompt-mode calibration mismatch:** Safety thresholds were calibrated on tight perturbed oracle boxes on `source_val`, not on `source_predicted` boxes from `CoarseProstateUNet`.
4. **Inverted proxy signals + slice-vs-volume weighting mismatch:** The two rules causing **`38/41` (`92.7%`)** of rejections — `excessive_foreground_area_change` (`34/41`) and `low_pre_post_prediction_stability` (`32/41`) — have **inverted** slice-level AUROCs (`0.3887` and `0.3589` for predicting candidate harm). Worse, the gate disproportionately rolled back **large mid-gland slices with strong positive TTA gains** (`+0.03` to `+0.08` Dice) while missing subtle harms on well-localized slices, producing a statistically significant 3D Dice drop **`B5 - B4 = -0.00369` (`p = 0.0114` paired t-test, `p = 0.0161` Wilcoxon, `9/12` patients worse)** and **`B5 - B2 = -0.00450` (`p = 0.0169` / `0.0161`, `10/12` worse)**.
5. **Confounded `failure_detection_auroc` evaluation (Design Bug):** `eval_prostate.py` scored `B5` with candidate `risk_old = relative_fg_change + (1 - pre_post_dice)` averaged over both accepted and rolled-back slices (where final harm was zeroed out), evaluated on `n = 12` patients with only **`2` positive failure cases** (`B5 < B1 - 0.005`).

---

## 1. Inspection of All `B5` Acceptance & Rejection Decisions

Across the `162` evaluated `HK` slices (`has_pred_fg == 1`):
- **Accepted (`121` slices, `74.69%`):** mean candidate gain `+0.00152`, median `0.00000`, `53` improved / `57` harmed / `11` unchanged (`42` harmed `< -0.005`, `39` improved `> +0.005`).
- **Rejected & Rolled Back (`41` slices, `25.31%` micro / `25.84%` macro):** mean candidate gain `-0.00324`, median `0.00000`, `17` improved / `13` harmed / `11` unchanged (all `11` unchanged are false-positive non-GT slices where `PreD = CandD = 0.0`).

### Confusion Matrix Against Actual Candidate Harm (`cand_gain < 0`)
| | Candidate Harmed (`< 0`) | Candidate Helped or Equal (`>= 0`) | Total |
| :--- | :---: | :---: | :---: |
| **Rejected by B5 (Rolled Back)** | **13** (`TP`) | **28** (`FP`: `17` helped + `11` FP-non-GT) | `41` |
| **Accepted by B5** | **57** (`FN`) | **64** (`TN`) | `121` |
| **Total** | `70` | `92` | `162` |

- **Precision (rejected truly harmed):** `13 / 41 = 31.7%`
- **Recall (harmful updates caught):** `13 / 70 = 18.6%`
- **Specificity (safe updates kept):** `64 / 92 = 69.6%`
- **At `cand_gain < -0.005`:** `TP = 12`, `FP = 29`, `FN = 42`, `TN = 79` (Precision `29.3%`, Recall `22.2%`).

### Key Slice-vs-Volume Paradox
Why is `B5 - B4 = -0.00369` at the 3D volume level even though the mean *slice* candidate gain of the `41` rejected slices is `-0.00324`?
- The worst negative candidate gains occurred on **tiny apex/base slices** with small voxel counts (e.g., `HK_Case42 Z=3`: `-0.1710`, `HK_Case42 Z=22`: `-0.1290`, `HK_Case40 Z=3`: `-0.0764`), which contribute relatively little to 3D volume Dice.
- Conversely, many rejected **mid-gland / high-voxel slices** had substantial positive gains discarded by rollback:
  - `HK_Case48 Z=7`: `+0.0842` (`RelFG = 0.306`, `PPDice = 0.819`)
  - `HK_Case47 Z=7`: `+0.0757` (`RelFG = 0.154`, `PPDice = 0.917`)
  - `HK_Case43 Z=4`: `+0.0537` (`RelFG = 0.149`, `PPDice = 0.908`)
  - `HK_Case38 Z=13`: `+0.0451` (`PostEnt = 0.00237`, `ConsL2 = 0.00103`)
  - `HK_Case41 Z=9`: `+0.0389` (`RelFG = 0.130`)
  - `HK_Case46 Z=6`: `+0.0342`, `Z=7`: `+0.0276`
  - `HK_Case45 Z=9`: `+0.0329` (`ConsL2 = 0.00203`)
  - `HK_Case40 Z=5`: `+0.0300`, `Z=6`: `+0.0166`
  - `HK_Case48 Z=17`: `+0.0154`

### Complete List of Rejected Slices (`41/162`)
| Patient | Z | Has GT | Pre Dice | Cand Dice | Cand Gain | RelFG | Pre-Post Dice | PostEnt | ConsL2 | Failed Rules |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `HK_Case38` | 5 | Yes | `0.6774` | `0.6823` | `+0.0049` | `0.2021` | `0.8876` | `0.00043` | `0.00014` | area + stability |
| `HK_Case38` | 13 | Yes | `0.8321` | `0.8772` | `+0.0451` | `0.1109` | `0.9322` | `0.00237` | `0.00103` | entropy + consistency |
| `HK_Case39` | 6 | Yes | `0.8670` | `0.8525` | `-0.0145` | `0.1496` | `0.9192` | `0.00057` | `0.00005` | area + stability |
| `HK_Case39` | 16 | Yes | `0.9278` | `0.9291` | `+0.0012` | `0.1369` | `0.9230` | `0.00104` | `0.00005` | area + stability |
| `HK_Case40` | 3 | Yes | `0.5807` | `0.5043` | `-0.0764` | `0.4135` | `0.7394` | `0.00023` | `0.00007` | area + stability |
| `HK_Case40` | 4 | Yes | `0.6653` | `0.6348` | `-0.0305` | `0.2545` | `0.8482` | `0.00041` | `0.00012` | area + stability |
| `HK_Case40` | 5 | Yes | `0.8381` | `0.8681` | `+0.0300` | `0.1948` | `0.8921` | `0.00044` | `0.00004` | area + stability |
| `HK_Case40` | 6 | Yes | `0.7946` | `0.8112` | `+0.0166` | `0.1610` | `0.9119` | `0.00032` | `0.00007` | area + stability |
| `HK_Case40` | 7 | Yes | `0.8915` | `0.8730` | `-0.0185` | `0.1350` | `0.9228` | `0.00041` | `0.00011` | area + stability |
| `HK_Case40` | 8 | Yes | `0.9161` | `0.9117` | `-0.0044` | `0.1375` | `0.9262` | `0.00047` | `0.00006` | area (solo) |
| `HK_Case40` | 17 | No | `0.0000` | `0.0000` | `0.0000` | `0.2709` | `0.8284` | `0.00076` | `0.00009` | area + stability |
| `HK_Case41` | 8 | Yes | `0.7201` | `0.7077` | `-0.0124` | `0.2579` | `0.8520` | `0.00043` | `0.00004` | area + stability |
| `HK_Case41` | 9 | Yes | `0.8535` | `0.8924` | `+0.0389` | `0.1298` | `0.9296` | `0.00039` | `0.00009` | area (solo) |
| `HK_Case42` | 3 | Yes | `0.4982` | `0.3273` | `-0.1710` | `0.3371` | `0.7928` | `0.00046` | `0.00000` | area + stability |
| `HK_Case42` | 19 | Yes | `0.9163` | `0.8830` | `-0.0333` | `0.1314` | `0.9297` | `0.00056` | `0.00010` | area (solo) |
| `HK_Case42` | 22 | Yes | `0.5655` | `0.4365` | `-0.1290` | `0.3017` | `0.8224` | `0.00019` | `0.00005` | area + stability |
| `HK_Case43` | 4 | Yes | `0.8771` | `0.9308` | `+0.0537` | `0.1485` | `0.9085` | `0.00039` | `0.00009` | area + stability |
| `HK_Case44` | 4 | No | `0.0000` | `0.0000` | `0.0000` | `0.1813` | `0.8992` | `0.00027` | `0.00004` | area + stability |
| `HK_Case44` | 6 | Yes | `0.8357` | `0.8133` | `-0.0225` | `0.3010` | `0.8228` | `0.00046` | `0.00011` | area + stability |
| `HK_Case44` | 14 | Yes | `0.5541` | `0.5673` | `+0.0132` | `0.0539` | `0.8888` | `0.00049` | `0.00043` | stability (solo) |
| `HK_Case45` | 4 | No | `0.0000` | `0.0000` | `0.0000` | `0.2105` | `0.8801` | `0.00026` | `0.00006` | area + stability |
| `HK_Case45` | 8 | Yes | `0.6736` | `0.6584` | `-0.0153` | `0.1770` | `0.9003` | `0.00033` | `0.00015` | area + stability |
| `HK_Case45` | 9 | Yes | `0.4504` | `0.4834` | `+0.0329` | `0.0879` | `0.9456` | `0.00204` | `0.00203` | consistency (solo) |
| `HK_Case45` | 12 | Yes | `0.8072` | `0.7793` | `-0.0279` | `0.1331` | `0.9278` | `0.00039` | `0.00008` | area (solo) |
| `HK_Case46` | 6 | Yes | `0.7319` | `0.7660` | `+0.0342` | `0.1443` | `0.9208` | `0.00041` | `0.00004` | area + stability |
| `HK_Case46` | 7 | Yes | `0.8350` | `0.8625` | `+0.0276` | `0.1416` | `0.9226` | `0.00040` | `0.00009` | area + stability |
| `HK_Case46` | 17 | No | `0.0000` | `0.0000` | `0.0000` | `0.2439` | `0.8611` | `0.00069` | `0.00033` | area + stability |
| `HK_Case47` | 4 | No | `0.0000` | `0.0000` | `0.0000` | `0.1890` | `0.8957` | `0.00028` | `0.00008` | area + stability |
| `HK_Case47` | 5 | No | `0.0000` | `0.0000` | `0.0000` | `0.1601` | `0.8973` | `0.00053` | `0.00014` | area + stability |
| `HK_Case47` | 7 | Yes | `0.7882` | `0.8639` | `+0.0757` | `0.1535` | `0.9169` | `0.00040` | `0.00008` | area + stability |
| `HK_Case47` | 15 | Yes | `0.8672` | `0.7775` | `-0.0897` | `0.1954` | `0.8912` | `0.00027` | `0.00026` | area + stability |
| `HK_Case47` | 16 | Yes | `0.6968` | `0.7203` | `+0.0236` | `0.1089` | `0.8876` | `0.00018` | `0.00006` | stability (solo) |
| `HK_Case47` | 18 | No | `0.0000` | `0.0000` | `0.0000` | `0.2326` | `0.8215` | `0.00040` | `0.00004` | area + stability |
| `HK_Case48` | 7 | Yes | `0.6905` | `0.7747` | `+0.0842` | `0.3064` | `0.8191` | `0.00059` | `0.00011` | area + stability |
| `HK_Case48` | 8 | Yes | `0.8134` | `0.8238` | `+0.0104` | `0.1344` | `0.9257` | `0.00044` | `0.00010` | area (solo) |
| `HK_Case48` | 17 | Yes | `0.9353` | `0.9507` | `+0.0154` | `0.1595` | `0.9133` | `0.00077` | `0.00006` | area + stability |
| `HK_Case48` | 19 | Yes | `0.0879` | `0.0929` | `+0.0050` | `0.0558` | `0.9547` | `0.00425` | `0.00147` | entropy + consistency |
| `HK_Case48` | 20 | No | `0.0000` | `0.0000` | `0.0000` | `0.1400` | `0.9238` | `0.00038` | `0.00006` | area (solo) |
| `HK_Case49` | 15 | No | `0.0000` | `0.0000` | `0.0000` | `0.1381` | `0.9090` | `0.00089` | `0.00020` | area + stability |
| `HK_Case49` | 16 | No | `0.0000` | `0.0000` | `0.0000` | `0.1046` | `0.9197` | `0.00093` | `0.00018` | stability (solo) |
| `HK_Case49` | 18 | No | `0.0000` | `0.0000` | `0.0000` | `0.0915` | `0.9041` | `0.00015` | `0.00003` | stability (solo) |

---

## 2 & 3. Verification of Exact Rollback & Episodic State Isolation (`PASS`)

Directly verified during full replay across all `162` evaluated `HK` slices:
- **Rollback checks executed:** `41 / 41`
  - Max absolute difference between restored adapter weights and `pre_snapshot["adapter"]`: **`0.0`** (bit-identical)
  - Optimizer state key mismatches: **`0`**
  - Returned mask vs `pre_mask` mismatches: **`0`**
- **Episodic state isolation checks executed:** `324 / 324` (after `B2` and `B5` on every slice)
  - Max absolute difference between `src_model.adapter` and original `B1` checkpoint weights: **`0.0`** (bit-identical)
- **Frozen backbone & `B0` identity adapter integrity:**
  - `b0_adapter_max_abs_diff`: **`0.0`**
  - `medsam_decoder_sample_max_abs_diff`: **`0.0`**
  - `medsam_bn_layers = 0`, `medsam_dropout_layers = 0`, `mask_decoder_bn_layers = 0`, `mask_decoder_dropout_layers = 0` — therefore `self.model.train(True)` in `src/adaptation/tta.py:167` does **not** alter frozen MedSAM inference behavior (though calling `self.model.adapter.train(True)` directly would still be cleaner practice).

---

## 4. Mathematical Correctness & Direction of Failure-Detection AUROC

1. **Formula correctness (`PASS`):** `compute_failure_detection_auroc` in `src/evaluation/metrics.py:151-162` calls `roc_auc_score(labels, scores)` where `label = 1` indicates failure/degradation and larger `scores` indicate higher predicted risk. Direction is mathematically correct.
2. **Identified Evaluation-Design Bugs (`scripts/eval_prostate.py:287-292, 389-394`):**
   - **Confounded risk score vs post-rollback label:** For `B5`, `risk_score = relative_fg_change + (1 - pre_post_dice)` records the **pre-rollback candidate** perturbation, then evaluates it against the **post-rollback** outcome `B5_dice < B1_dice - 0.005`. On rolled-back slices, the candidate risk is high while final harm is identically `0.0`!
   - **Inconsistent score across methods:** `B5` used `relative_fg_change + (1 - pre_post_dice)`, whereas `B2`/`B3`/`B4` used `post_entropy` — so reported AUROCs across methods are **not apples-to-apples**.
   - **Severe small-n instability:** At patient level (`n = 12`), `B5 < B1 - 0.005` contains only **`2` positive cases** (`HK_Case41`, `HK_Case45`). Changing the patient-level failure definition to `< 0.0` (`7/12` positives) drops `B5`'s `old_code_risk` AUROC from **`0.4500` to `0.2571`** (`0.2222` against `B4 < B1`).

### Recomputed Slice-Level AUROCs on Candidate Harm (`B5`, `n = 162` slices)
| Indicator (higher = predicted higher risk) | `cand_gain < 0` (`70/162`) | `cand_gain < -0.005` (`54/162`) | `final_gain < -0.005` (`42/162`) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **`adapter_l2_drift`** | **`0.5832`** | `0.5334` | **`0.6401`** | Weakly right direction |
| **`entropy_delta (post - pre)`** | **`0.5826`** | **`0.5979`** | `0.5151` | Right direction (smaller drop = higher risk) |
| `post_prompt_consistency_l2` | `0.5139` | `0.5216` | `0.5803` | Near chance on candidate harm |
| `post_entropy` | `0.4821` | `0.4649` | `0.5551` | Near chance / slightly inverted |
| `pre_entropy` | `0.4222` | `0.4071` | `0.4982` | Inverted (uncertain slices improve more) |
| `neg_entropy_delta (pre - post)` | `0.4174` | `0.4021` | `0.4849` | Inverted (expected mirror of `entropy_delta`) |
| `relative_fg_change` | **`0.3887`** | `0.4854` | `0.3236` | **Inverted!** |
| `risk_old (rel_fg + 1-pre_post_dice)` | **`0.3731`** | `0.4709` | `0.3077` | **Inverted!** |
| `1 - pre_post_dice` | **`0.3589`** | `0.4494` | `0.2881` | **Inverted!** |

---

## 5. Which Safety Thresholds Trigger the Most Rejections (& Source-Val Calibration Bug)

### A. Rule-by-Rule Rejection Breakdown on `HK` (`41` rejected slices total)
| Safety Rule | Active Threshold (`first60_pert q90`) | Total Triggers | `%` of `162` Slices | Solo Triggers | Mean Cand. Gain (Failed) | Improved / Harmed / Unch. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`excessive_foreground_area_change`** | `> 0.1285` | **`34`** | `20.99%` | `6` | `-0.00742` | `12 / 13 / 9` |
| **`low_pre_post_prediction_stability`** | `< 0.9236` | **`32`** | `19.75%` | `4` | `-0.00623` | `12 / 10 / 10` |
| `poor_prompt_consistency` | `> 0.000856` | `3` | `1.85%` | `1` | **`+0.02767`** | **`3 / 0 / 0`** |
| `high_post_adaptation_entropy` | `> 0.002264` | `2` | `1.23%` | `0` | **`+0.02504`** | **`2 / 0 / 0`** |
| `excessive_adapter_parameter_drift` | `> 0.3086` | `0` | `0.0%` | `0` | — | — |
| `empty_or_undersegmented_mask` | `< 0.0001` | `0` | `0.0%` | `0` | — | — |
| `all_foreground_collapse` | `> 0.85` | `0` | `0.0%` | `0` | — | — |

**Dominant overlap:** `excessive_foreground_area_change + low_pre_post_prediction_stability` fired together on **`28 / 41` (`68.3%`)** of all rejected slices (they measure nearly the same quantity!). Meanwhile, `poor_prompt_consistency` and `high_post_adaptation_entropy` rejected **`5` rule-events — 100% of which improved Dice**!

### B. Source-Validation Calibration Bugs Discovered
In `scripts/eval_prostate.py:58-100`:
- **Sequential truncation bug (`max_cases=60`):** `source_val_slices.csv` contains **`270` slices across `5` sites** (`BIDMC`: 45, `BMC`: 48, `I2CVB`: 84, `RUNMC`: 60, `UCL`: 33), sorted by `patient_id`. Reading the first `60` rows calibrated thresholds using **only 3 patients from 2 sites** (`BIDMC_Case06`: 29, `BIDMC_Case08`: 16, `BMC_Case03`: 15) — **`0` slices from `I2CVB`, `RUNMC`, or `UCL`**.
- **Conjunctive false-rejection rate on *clean in-distribution `source_val` itself*:**
| Calibration Set & Quantile | Evaluated On (`source_val`) | Rejected Slices | In-Distribution False-Rejection Rate |
| :--- | :--- | :---: | :---: |
| `first60_pert` (`q=0.90`) [current] | All `270` perturbed `source_val` | `73 / 270` | **`27.04%`** |
| `first60_pert` (`q=0.90`) [current] | All `259` `source_predicted` `source_val` | `76 / 259` | **`29.34%`** |
| `all270_pert` (`q=0.90`) | Self (`270`) | `88 / 270` | **`32.59%`** |
| `all_source_pred` (`q=0.90`) | Self (`259`) | `89 / 259` | **`34.36%`** |
| `all270_pert` (`q=0.95`) | Self (`270`) | `47 / 270` | `17.41%` |
| `all_source_pred` (`q=0.95`) | Self (`259`) | `45 / 259` | `17.37%` |

Even on **clean source data**, `q = 0.90` across 5 simultaneous `AND` rules destroys **one-third** of all adaptations!

---

## 6. Does Entropy Reduction Correlate With Actual Segmentation Improvement?

**Yes — weakly, monotonically, and statistically significantly in the expected direction** (more negative `entropy_delta = post_entropy - pre_entropy` corresponds to *positive* Dice gain):

| Method (`n = 162` slices) | Metric vs Slice Dice Gain | Pearson `r` (`p`) | Spearman `rho` (`p`) |
| :--- | :--- | :---: | :---: |
| **`B5` (Combined TTA candidate)** | **`entropy_delta (post - pre)`** | **`-0.2089` (`0.0076`)** | **`-0.2244` (`0.0041`)** |
| **`B2` (Entropy-only TTA)** | **`entropy_delta (post - pre)`** | **`-0.1850` (`0.0184`)** | **`-0.1681` (`0.0325`)** |
| `B5` | `pre_entropy` | `+0.2085` (`0.0078`) | `+0.2219` (`0.0046`) |
| `B5` | `post_entropy` | `+0.1793` (`0.0224`) | `+0.1401` (`0.0754`) |
| `B5` | `post_cons_l2` | `+0.1569` (`0.0462`) | `+0.0303` (`0.7015`) |
| `B5` | `relative_fg_change` | `-0.2333` (`0.0028`) | `+0.0961` (`0.2238`) |
| `B5` | `pre_post_dice` | `+0.2578` (`0.0009`) | `-0.1081` (`0.1707`) |
| `B5` | `adapter_l2_drift` | `+0.0185` (`0.8149`) | `-0.1254` (`0.1118`) |

**Key takeaway:** Look at the paradox between `entropy_delta` and `post_entropy`:
- `relative_fg_change` and `pre_post_dice` show significant **Pearson** `r` only because of ~3 extreme apex/base outlier slices (their **Spearman** `rho` is near zero / reversed sign!).
- Higher **`pre_entropy`** and **`post_entropy`** actually correlate **positively** with Dice gain (`+0.2085` / `+0.1793`), because uncertain boundary slices have the largest headroom to improve. The current gate mistakenly penalized **absolute `post_entropy`** instead of **entropy divergence (`entropy_delta > 0`)**.

---

## 7. Bounding-Box Localization Failure vs. Adaptation Failure

Across the `140` GT-positive evaluated `HK` slices:
- **`box_iou` vs `pre_dice` (`B1`):** Pearson **`r = +0.9319` (`p < 1e-5`)**, Spearman **`rho = +0.8567` (`p < 1e-5`)** — localization quality explains ~87% of baseline segmentation variance!
- **`box_iou` vs `cand_gain` (`B4/B5`):** Pearson `r = -0.0013` (`p = 0.9875`), Spearman `rho = -0.1277` (`p = 0.1327`) — no linear correlation.

### Stratified Analysis: Good vs. Poor Boxes
| Slice Subgroup | `n` | Mean `B1` Pre-Dice | Mean Cand. Gain | Mean `B5` Final Gain | `%` Cand. Harmed | `B5` Rollback Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Good Box (`IoU >= 0.70`)** | `76` | `0.9307` | **`-0.00169`** | `-0.00091` | **`56.6%`** | `10.53%` |
| **Poor Box (`IoU < 0.70`)** | `64` | `0.7070` | **`+0.00280`** | **`+0.00395`** | `42.2%` | **`34.38%`** |
| **False-Positive Box (`GT = 0`)** | `22` | `0.0000` | `0.00000` | `0.00000` | `0.0%` | `50.00%` (`11/22`) |

**Major insight:** TTA behaves **oppositely** across box regimes:
- On **already-accurate boxes** (`IoU >= 0.70`, `Pre-Dice = 0.931`), TTA is slightly harmful (`56.6%` slices harmed, matching the oracle-box finding where `B4` dropped `B1` from `0.9330 -> 0.9230`), yet the gate only rolls back `10.5%`.
- On **poorly localized boxes** (`IoU < 0.70`, including endorectal coil cases like `HK_Case41` mean `IoU = 0.5304` and `HK_Case45` mean `IoU = 0.4813`), TTA is net helpful (`+0.00280`), yet the gate rolls back **`34.4%` (`3.3x` higher)**. Note that `B5` still slightly beat `B4` *inside* the poor-box bin (`+0.00395` vs `+0.00280`) because it caught the three catastrophic tiny apex/base drops.

---

## 8. Denominator & Aggregation-Level Verification

| Metric | Exact Numerator / Denominator | Value | Reported Value | Aggregation Level |
| :--- | :--- | :---: | :---: | :--- |
| Total `target_test_slices.csv` rows | `12 patients x 24 slices` | `288` | — | All axial slices |
| Slices evaluated by `B0`–`B5` | `has_pred_fg == 1` (`140` GT+ + `22` FP) | `162` | — | Predicted-positive slices |
| GT-positive slices missed completely | `has_gt_fg == 1 & has_pred_fg == 0` | `18` | — | Box locator false negatives |
| **Rollback rate (micro slice-level)** | `41 / 162` | **`25.31%`** | — | Pooled across all evaluated slices |
| **Rollback rate (macro patient-level)** | `mean(patient_rollback_rate, n=12)` | **`25.84%`** | `25.84%` | Equal-weight average across 12 patients |
| **Neg. transfer rate (`B5 - B1 < 0`, patient 3D)** | `7 / 12` | **`58.33%`** | `58.3%` | Patient 3D volume Dice |
| Neg. transfer rate (`B5 - B1 < -0.005`, patient 3D) | `2 / 12` | `16.67%` | — | Patient 3D volume Dice |
| Neg. transfer rate (`B5 - B1 < -0.01`, patient 3D) | `0 / 12` | `0.00%` | — | Patient 3D volume Dice |
| Neg. transfer rate (candidate slice `< 0`) | `70 / 162` (`70/140` of GT+) | `43.21%` (`50.0%`) | — | 2D slice Dice |
| Neg. transfer rate (final slice `< 0`) | `57 / 162` (`57/140` of GT+) | `35.19%` (`40.7%`) | — | 2D slice Dice |

**Inconsistency documented:** `eval_prostate.py` reports `rollback_rate` as **macro slice-level** (`25.84%`) while reporting `negative_transfer_rate` as **patient 3D volume-level with `harm_threshold = 0.0`** (`58.3%`) and `failure_detection_auroc` as **patient 3D volume-level with `harm_threshold = -0.005`** (`2/12` positives).

---

## 9. Patient-Level Paired Comparisons (`B1`, `B2`, `B4`, `B5`)

| Patient | Eval Slices | Rej. (`%`) | Mean Box IoU | `B1` Dice | `B2` Dice | `B4` Dice | `B5` Dice | `B2 - B1` | `B4 - B1` | `B5 - B1` | `B5 - B4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HK_Case38` | 16 | `2` (`12.5%`) | `0.6981` | `0.8730` | `0.8857` | `0.8838` | `0.8777` | `+0.0127` | `+0.0108` | `+0.0047` | `-0.0061` |
| `HK_Case39` | 13 | `2` (`15.4%`) | `0.7550` | `0.8650` | `0.8603` | `0.8637` | `0.8647` | `-0.0047` | `-0.0013` | `-0.0004` | `+0.0009` |
| `HK_Case40` | 15 | `7` (`46.7%`) | `0.6545` | `0.7986` | `0.8148` | `0.8132` | `0.8084` | `+0.0162` | `+0.0146` | `+0.0098` | `-0.0048` |
| `HK_Case41` | 7 | `2` (`28.6%`) | `0.5304` | `0.6093` | `0.6043` | `0.6018` | `0.6019` | `-0.0049` | `-0.0075` | `-0.0073` | `+0.0001` |
| `HK_Case42` | 19 | `3` (`15.8%`) | `0.7488` | `0.8987` | `0.8935` | `0.8956` | `0.8991` | `-0.0052` | `-0.0031` | `+0.0004` | `+0.0035` |
| `HK_Case43` | 12 | `1` (`8.3%`) | `0.7315` | `0.8252` | `0.8288` | `0.8234` | `0.8217` | `+0.0037` | `-0.0018` | `-0.0035` | `-0.0017` |
| `HK_Case44` | 14 | `3` (`21.4%`) | `0.6733` | `0.7386` | `0.7418` | `0.7361` | `0.7346` | `+0.0032` | `-0.0025` | `-0.0040` | `-0.0015` |
| `HK_Case45` | 10 | `4` (`40.0%`) | `0.4813` | `0.5359` | `0.5285` | `0.5307` | `0.5278` | `-0.0074` | `-0.0052` | `-0.0081` | `-0.0029` |
| `HK_Case46` | 14 | `3` (`21.4%`) | `0.6865` | `0.8015` | `0.8175` | `0.8185` | `0.8099` | `+0.0159` | `+0.0169` | `+0.0084` | `-0.0085` |
| `HK_Case47` | 14 | `6` (`42.9%`) | `0.5586` | `0.6563` | `0.6611` | `0.6627` | `0.6583` | `+0.0048` | `+0.0064` | `+0.0021` | `-0.0044` |
| `HK_Case48` | 14 | `5` (`35.7%`) | `0.6865` | `0.8216` | `0.8275` | `0.8288` | `0.8189` | `+0.0058` | `+0.0071` | `-0.0027` | `-0.0098` |
| `HK_Case49` | 14 | `3` (`21.4%`) | `0.7300` | `0.7694` | `0.7794` | `0.7751` | `0.7660` | `+0.0100` | `+0.0056` | `-0.0035` | `-0.0091` |

---

## 10. Uncertainty Estimates for Existing `n = 12` Patient Results

### A. Cohort-Level 3D Dice (`10,000` bootstrap resamples & Student-t 95% CIs)
| Method | Mean | SD | Median | IQR | 95% Bootstrap CI | 95% t-CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** | `0.7564` | `0.1132` | `0.7914` | `[0.7170, 0.8297]` | `[0.6916, 0.8132]` | `[0.6845, 0.8283]` |
| **B1** | `0.7661` | `0.1120` | `0.8001` | `[0.7180, 0.8351]` | `[0.7022, 0.8232]` | `[0.6949, 0.8373]` |
| **B2** | **`0.7703`** | `0.1153` | **`0.8161`** | `[0.7216, 0.8367]` | `[0.7044, 0.8285]` | `[0.6970, 0.8435]` |
| **B3** | `0.7675` | `0.1077` | `0.8054` | `[0.7089, 0.8363]` | `[0.7064, 0.8222]` | `[0.6991, 0.8360]` |
| **B4** | `0.7694` | `0.1153` | `0.8158` | `[0.7178, 0.8375]` | `[0.7036, 0.8277]` | `[0.6962, 0.8427]` |
| **B5** | `0.7658` | `0.1151` | `0.8092` | `[0.7155, 0.8324]` | `[0.7000, 0.8242]` | `[0.6926, 0.8389]` |

### B. Paired Differences Across Methods (`n = 12` patients)
| Pair (`A - B`) | Mean Diff | Median Diff | Cohen's `dz` | 95% Bootstrap CI | Paired `t` p | Wilcoxon p | Sign-Test p | Improved / Harmed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1 - B0`** | `+0.00968` | `+0.00891` | `+0.538` | `[+0.00007, +0.01931]` | `0.0894` | `0.0640` | `0.1460` | `9 / 3` |
| `B2 - B1` | `+0.00416` | `+0.00425` | `+0.495` | `[-0.00028, +0.00872]` | `0.1142` | `0.2036` | `0.3877` | `8 / 4` |
| `B4 - B1` | `+0.00335` | `+0.00215` | `+0.418` | `[-0.00091, +0.00779]` | `0.1760` | `0.2661` | `1.0000` | `6 / 6` |
| `B5 - B1` | `-0.00034` | `-0.00155` | `-0.060` | `[-0.00332, +0.00286]` | `0.8398` | `0.8501` | `0.7744` | `5 / 7` |
| `B5 - B0` | `+0.00934` | `+0.00881` | `+0.633` | `[+0.00166, +0.01747]` | `0.0506` | **`0.0425`** | `0.1460` | `9 / 3` |
| **`B5 - B4`** | **`-0.00369`** | **`-0.00364`** | **`-0.876`** | **`[-0.00597, -0.00144]`** | **`0.0114`** | **`0.0161`** | `0.1460` | **`3 / 9`** |
| **`B5 - B2`** | **`-0.00450`** | **`-0.00674`** | **`-0.812`** | **`[-0.00737, -0.00142]`** | **`0.0169`** | **`0.0161`** | **`0.0386`** | **`2 / 10`** |
| `B4 - B2` | `-0.00081` | `-0.00031` | `-0.256` | `[-0.00253, +0.00086]` | `0.3947` | `0.4697` | `1.0000` | `6 / 6` |

**Interpretation:** All differences among `B1`, `B2`, `B3`, `B4`, and `B5` are small (`< 0.005` Dice), and `n = 12` has low statistical power for detecting subtle positive gains (`B2 - B1` and `B4 - B1` cross zero). However, the **harm introduced by the current overly strict safety gate (`B5 - B4`, `B5 - B2`) IS statistically significant (`p < 0.02`)** even at `n = 12`!

---

## 11. Prioritized, Leakage-Free Safety-Gate Improvement Plan

> **Strict Validation Rule:** Every threshold, rule weight, or risk formula below MUST be calibrated and selected **exclusively on `source_val`** (never on `HK` labels), then evaluated on the **other 5 held-out LOVO folds** (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`) as independent confirmation.

1. **Priority 1 — Fix `source_val` Calibration Sampling & Prompt Mode (`scripts/eval_prostate.py`):**
   - Remove the sequential `max_cases=60` truncation; calibrate across **all `source_val` slices stratified across all 5 source sites**.
   - Calibrate using the **exact same `source_predicted` prompt protocol** used at test time (separate threshold set if an oracle upper bound is run).
2. **Priority 2 — Replace Conjunctive `AND` Quantile Gating with Family-Wise Error Control or Calibrated Risk Scoring:**
   - Replace 5 redundant `q = 0.90` gates (`34.4%` source self-rejection!) with either:
     - **A. Hard catastrophe guards only** (`non_finite`, `empty_mask`, `all_foreground`, extreme `pre_post_dice < 0.50` / `relative_fg_change > 0.50` calibrated at `q = 0.99` on source validation), **or**
     - **B. Single univariate/logistic risk score** fit on `source_val` predicting actual adaptation harm `cand_dice < pre_dice - delta` using the aligned indicators (`entropy_delta`, `adapter_l2_drift`, `post_cons_l2`, and `pre_post_dice`), calibrated to a controlled target false-rejection budget (e.g., `<= 5%` on `source_val`).
3. **Priority 3 — Fix `entropy` Rule & Remove Redundant Area+Stability Double-Counting:**
   - Replace upper-bounded `post_entropy > threshold` (which rejects uncertain high-gain slices!) with **non-improvement / divergence checks** (`entropy_delta > 0` or `post_entropy > pre_entropy`).
   - Drop or relax tight `relative_fg_change` / `pre_post_dice` gates that primarily fire on valid boundary corrections.
4. **Priority 4 — Fix Evaluation & Failure-Detection Reporting:**
   - Report **candidate-level AUROC** (risk score predicting actual candidate harm `post_dice < pre_dice - delta`) **separately** from **final-pipeline gain** (`B5 - B1`), using the **same** risk score across methods where compared.
   - Report **both** micro (`rejected / total_slices`) and macro (patient-mean) rollback rates, plus negative transfer rates at multiple predefined thresholds (`0.0`, `-0.005`, `-0.01`, `-0.02`).
5. **Priority 5 — Address the Upstream Localization Bottleneck (`Box IoU`, `r = 0.9319`):**
   - Because `HK_Case41` (endorectal coil) and `HK_Case45` lose `~0.33–0.40` Dice purely from oversized/misplaced 2D boxes, train a stronger multi-scale/domain-augmented coarse localizer (or add 3D slice-continuity smoothing/outlier rejection across `z` inside source sites) before expecting TTA alone to close the `0.766 -> 0.933` gap.
6. **Priority 6 — Cleanliness Fix:**
   - Switch `self.model.train(True)` in `src/adaptation/tta.py:167` to `self.model.adapter.train(True)` so frozen backbone submodules stay strictly in `.eval()` mode even if future architectures include BatchNorm/Dropout.

---

## 12. Individual Verification of All 31 Affine Corrections & Unresolved Alignment Uncertainties

All `31` cases in `results/prostate_diagnosis/affected_31_cases_details.json` share `shape_match = True`, `spacing_match = True`, `LPS/LPS` orientation, and `qform_code = 1, sform_code = 0`. Raw files remain untouched; synchronized files reside in `prostate_corrected/`.

| # | Site / Case | Shape | Spacing `(x, y, z)` mm | `rot_max_diff` | `trans_max_diff` (mm) | Unique Labels | FG Vol (mL) | Center of Mass `(x,y,z)` | Visual Overlay Verified? | Unresolved Uncertainty / Note |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `BMC_Case06` | `(384,384,32)` | `(0.417, 0.417, 3.000)` | `9.59e-07` | `0.00002` | `[0,1,2]` | `19.87` | `[0.525,0.468,0.326]` | **Yes** (`BMC_Case06_raw_voxel_overlay.png`) | None — float32 rounding only |
| 2 | `RUNMC_Case00` | `(384,384,15)` | `(0.500, 0.500, 4.000)` | `4.01e-06` | `2.00135` | `[0,1,2]` | `46.57` | `[0.516,0.462,0.451]` | **Yes** (`raw` + `voxel_vs_resampled`) | None — base `Z=13` preserved |
| 3 | `RUNMC_Case01` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `73.16` | `[0.529,0.488,0.512]` | **Yes** (`RUNMC_Case01_raw_voxel_overlay.png`) | None — capsule exact |
| 4 | `RUNMC_Case02` | `(384,384,24)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `70.60` | `[0.488,0.429,0.490]` | **Yes** (`RUNMC_Case02_raw_voxel_overlay.png`) | None — capsule exact |
| 5 | `RUNMC_Case03` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `80.88` | `[0.448,0.481,0.541]` | No (math only) | Pending visual spot-check |
| 6 | `RUNMC_Case04` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `2.35e-07` | `1.81035` | `[0,1,2]` | `44.89` | `[0.483,0.450,0.581]` | No (math only) | Pending visual spot-check |
| 7 | `RUNMC_Case05` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `57.27` | `[0.520,0.509,0.472]` | No (math only) | Pending visual spot-check |
| 8 | `RUNMC_Case06` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `16.82` | `[0.512,0.506,0.677]` | No (math only) | Small vol (`16.8 mL`), high `Z` COM (`0.677`); check visually |
| 9 | `RUNMC_Case07` | `(384,384,15)` | `(0.500, 0.500, 4.000)` | `3.17e-08` | `2.00052` | `[0,1,2]` | `48.79` | `[0.496,0.523,0.515]` | No (math only) | Pending visual spot-check |
| 10 | `RUNMC_Case08` | `(384,384,17)` | `(0.500, 0.500, 4.000)` | `2.08e-07` | `2.01427` | `[0,1,2]` | `131.49` | `[0.501,0.514,0.470]` | No (math only) | Large vol (`131.5 mL`, likely BPH); check visually |
| 11 | `RUNMC_Case09` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `47.33` | `[0.508,0.399,0.464]` | No (math only) | Pending visual spot-check |
| 12 | `RUNMC_Case10` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `44.64` | `[0.493,0.447,0.522]` | No (math only) | Pending visual spot-check |
| 13 | `RUNMC_Case11` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `68.20` | `[0.481,0.470,0.510]` | No (math only) | Pending visual spot-check |
| 14 | `RUNMC_Case12` | `(384,384,15)` | `(0.500, 0.500, 4.000)` | `4.76e-07` | `2.01427` | `[0,1,2]` | `111.81` | `[0.480,0.544,0.535]` | No (math only) | Large vol (`111.8 mL`); check visually |
| 15 | `RUNMC_Case13` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `29.52` | `[0.497,0.512,0.508]` | No (math only) | Pending visual spot-check |
| 16 | `RUNMC_Case14` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `2.38e-07` | `1.80000` | `[0,1,2]` | `49.05` | `[0.515,0.480,0.520]` | No (math only) | Pending visual spot-check |
| 17 | `RUNMC_Case15` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `2.36e-07` | `1.76729` | `[0,1,2]` | `59.29` | `[0.503,0.434,0.480]` | **Yes** (`raw` + `voxel_vs_resampled`) | None — base `Z=15` preserved |
| 18 | `RUNMC_Case16` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | **`312.95`** | `[0.512,0.495,0.499]` | No (math only) | **FLAGGED OUTLIER:** `312.95 mL` foreground volume — must visually verify before `RUNMC` LOVO fold! |
| 19 | `RUNMC_Case17` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `35.54` | `[0.513,0.498,0.507]` | No (math only) | Pending visual spot-check |
| 20 | `RUNMC_Case18` | `(384,384,18)` | `(0.500, 0.500, 4.000)` | `8.14e-07` | `1.97021` | **`[0,2]`** | `106.00` | `[0.552,0.530,0.489]` | **Yes** (`voxel_vs_resampled`) | Alignment verified (`Z=17` base exact); **label `1` absent** (`[0,2]` only — unaffected under `mask > 0`) |
| 21 | `RUNMC_Case19` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `23.95` | `[0.475,0.480,0.445]` | No (math only) | Pending visual spot-check |
| 22 | `RUNMC_Case20` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `94.14` | `[0.506,0.515,0.471]` | No (math only) | Pending visual spot-check |
| 23 | `RUNMC_Case21` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `50.81` | `[0.504,0.514,0.466]` | No (math only) | Pending visual spot-check |
| 24 | `RUNMC_Case22` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `73.24` | `[0.505,0.533,0.470]` | No (math only) | Pending visual spot-check |
| 25 | `RUNMC_Case23` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `106.16` | `[0.512,0.448,0.509]` | No (math only) | Pending visual spot-check |
| 26 | `RUNMC_Case24` | `(384,384,19)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `65.65` | `[0.494,0.495,0.504]` | No (math only) | Pending visual spot-check |
| 27 | `RUNMC_Case25` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `93.73` | `[0.505,0.470,0.500]` | No (math only) | Pending visual spot-check |
| 28 | `RUNMC_Case26` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `75.42` | `[0.497,0.494,0.472]` | No (math only) | Pending visual spot-check |
| 29 | `RUNMC_Case27` | `(384,384,15)` | `(0.500, 0.500, 4.000)` | `2.68e-07` | `2.00052` | `[0,1,2]` | `98.14` | `[0.507,0.530,0.386]` | No (math only) | Pending visual spot-check |
| 30 | `RUNMC_Case28` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `2.34e-07` | `1.79120` | `[0,1,2]` | `65.62` | `[0.487,0.473,0.516]` | No (math only) | Pending visual spot-check |
| 31 | `RUNMC_Case29` | `(384,384,20)` | `(0.521, 0.521, 3.600)` | `0.00e+00` | `1.80000` | `[0,1,2]` | `38.70` | `[0.506,0.497,0.561]` | **Yes** (`RUNMC_Case29_raw_voxel_overlay.png`) | None — capsule exact |

### Unresolved Alignment Uncertainties (Documented Honestly)
1. **Visual verification coverage:** `7 / 31` affected cases (`BMC_Case06`, `RUNMC_Case00`, `Case01`, `Case02`, `Case15`, `Case18`, `Case29`) have directly inspected tri-planar overlays; the remaining **`24 / 31` `RUNMC` cases** were corrected solely by matching the identical header-offset signature (`vox_shift = [0.6, 0.6, 0.5]`, `rot_diff <= 4.76e-7`).
2. **Volume outlier flag (`RUNMC_Case16`):** Foreground volume is **`312.95 mL`** (far above typical prostate size `20–100 mL`). It requires direct visual inspection before `RUNMC` is used as a held-out evaluation site. (Secondary spot-checks recommended: `RUNMC_Case06` `16.82 mL`, `RUNMC_Case08` `131.49 mL`, `RUNMC_Case12` `111.81 mL`.)
3. **Note on `RUNMC_Case18`:** Contains only labels `[0, 2]` (label `1` absent), though tri-planar inspection verified exact whole-prostate capsule/base alignment under `mask > 0`.
