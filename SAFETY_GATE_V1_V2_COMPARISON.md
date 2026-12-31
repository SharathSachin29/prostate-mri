# SAFETY_GATE_V1_V2_COMPARISON.md — SAFE-MedSAM V1 vs. V2 Comparison (`HK` Exploratory)

> **Important Scientific Disclosure:** All `HK` target evaluations below are **exploratory only** because `HK` (`12` patients) was previously inspected during the diagnostic audit. No thresholds, features, or weights were tuned on `HK` labels; `configs/calibration_v2_HK.json` was frozen strictly from source-only 5-site LOSO internal validation (`SOURCE_VALIDATION_CALIBRATION_REPORT.md`). **Do not interpret these numbers as independent confirmatory evidence.**

---

## 1. Side-by-Side Comparison (`HK`, `source_predicted` Label-Free Protocol, `n = 12` Patients / `162` Evaluated Slices)

*(V1 `B0`–`B5` figures preserved untouched from `results/metrics/prostate_HK_label_free/`; V2 `B6`–`B8` figures from `results/metrics/prostate_HK_v2_exploratory/v2_exploratory_summary.json`.)*

| Method | Gate / Calibration Design | Mean 3D Dice | IoU | HD95 (mm) | Micro / Macro Rollback | Pat. NT (`<0`) | Pat. NT (`<-0.005`) | Slice Final Gain | Cand. Harm AUROC (`< -0.005`) | Cand. Harm AUPRC (`< -0.005`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** | Pretrained MedSAM Zero-Shot | `0.7564` | `0.6197` | `14.606` | `0.0% / 0.0%` | `75.0%` | `58.3%` | — | — | — |
| **B1** | Source-Trained Adapter (No TTA) | `0.7661` | `0.6324` | `14.261` | `0.0% / 0.0%` | — | — | — | — | — |
| **B2** | Entropy-Only TTA (Ungated) | **`0.7703`** | **`0.6386`** | `14.102` | `0.0% / 0.0%` | **`33.3%`** | — | — | — | — |
| **B4** | Combined TTA (Ungated) | `0.7694` | `0.6375` | **`14.082`** | `0.0% / 0.0%` | `50.0%` | `16.7%` | `+0.00032` | `0.5331` | `0.3607` |
| **B5 (V1)** | Legacy V1 Gate (`first60_pert q90`) | `0.7658` | `0.6326` | `14.274` | `25.3% / 25.8%` | `58.3%` | `16.7%` | — | *`0.450` (legacy confounded)* | — |
| **B6 (V2 Abl.)** | V1 Conjunctive Gate + Full Balanced `source_val` | `0.7657` | `0.6324` | `14.272` | `27.8% / 28.7%` | `58.3%` | `16.7%` | `+0.00119` | `0.4705` | `0.3808` |
| **B7 (V2 Abl.)** | Hard Catastrophe Guards Only | `0.7694` | `0.6375` | **`14.082`** | `0.0% / 0.0%` | `50.0%` | `16.7%` | `+0.00032` | `0.5331` | `0.3607` |
| **B8 (V2 Frozen)** | Catastrophe + `B8_drift_cov90` | `0.7694` | `0.6375` | **`14.082`** | `0.0% / 0.0%` | `50.0%` | `16.7%` | `+0.00032` | `0.5331` | `0.3607` |

*(For `B4`, `B7`, and `B8`, candidate harm AUROC/AUPRC evaluates the same frozen `B8_drift_cov90` risk score against pre-rollback candidate harm `cand_dice < pre_dice - 0.005`, `54/162` positive slices. For `B6`, it evaluates V1's `rel_fg + (1 - pre_post_dice)` risk score on pre-rollback candidates. Peak GPU VRAM during V2 evaluation: `615.1 MiB`.)*

---

## 2. Paired Patient-Level Comparisons (`n = 12` Patients, `10,000` Bootstrap Resamples)

| Pair (`A - B`) | Mean Diff | Median Diff | Cohen's `dz` | 95% Bootstrap CI | Paired `t` p | Wilcoxon p | Improved / Harmed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B8 - B0`** | **`+0.01303`** | **`+0.01363`** | **`+0.919`** | **`[+0.00556, +0.02073]`** | **`0.0087`** | **`0.0049`** | **`11 / 1`** |
| **`B8 - B6`** | **`+0.00374`** | **`+0.00364`** | **`+0.802`** | **`[+0.00124, +0.00625]`** | **`0.0180`** | **`0.0269`** | **`9 / 3`** |
| `B8 - B1` | `+0.00335` | `+0.00215` | `+0.417` | `[-0.00092, +0.00779]` | `0.1767` | `0.2661` | `6 / 6` |
| `B6 - B1` | `-0.00039` | `-0.00154` | `-0.076` | `[-0.00305, +0.00244]` | `0.7960` | `0.6772` | `5 / 7` |
| `B8 - B4` | `0.00000` | `0.00000` | `0.000` | `[0.00000, 0.00000]` | `1.0000` | `1.0000` | `0 / 0` (12 tied) |
| `B8 - B7` | `0.00000` | `0.00000` | `0.000` | `[0.00000, 0.00000]` | `1.0000` | `1.0000` | `0 / 0` (12 tied) |

---

## 3. Honest Scientific Interpretation

1. **What V2 Definitively Fixed:**
   - **Proved `B6` alone fails:** Fixing the `max_cases=60` calibration truncation while keeping V1's conjunctive `AND` gate (`B6`) increased rollback (`25.3% -> 27.8%`) and kept 3D Dice flat at `0.7657` (`B8 - B6 = +0.00374`, `p = 0.0180`). This isolates the **root architectural defect**: conjunctive gating on inverted area-change/stability rules.
   - **Eliminated V1's harmful over-rejection:** Replacing V1's conjunctive gate with `B7` catastrophe guards and frozen `B8` completely recovered the `0.0036` Dice lost by V1 (`0.7658 -> 0.7694`), improved HD95 (`14.274 -> 14.082 mm`), and cut patient-level negative transfer (`58.3% -> 50.0%`).
   - **Stronger separation from frozen MedSAM (`B0`):** `B8` beats `B0` by **`+0.01303`** 3D Dice (`11/12` patients improved, `Wilcoxon p = 0.0049`).

2. **What V2 Did *Not* Achieve (Reported Honestly):**
   - **Frozen `B8` (`B8_drift_cov90`) triggered `0` rollbacks on `HK`**, because `HK` slice drifts stayed at `max = 0.3071` — just below the frozen source-calibrated threshold `0.3082` (`mean 0.2989 + 1.3461 * 0.00695`). Thus `B8` **ties** `B4` and `B7` (`0.7694`) and does **not** surpass `B2` (`0.7703`) or achieve selective harm reduction beyond ungated `B4` on `HK`.
   - **Subtle harm prediction remains weak:** Even on `source_val`, no single label-free indicator achieved strong cross-site harm discrimination (`AUROC_005 = 0.49–0.52`; `AUROC_<0 = 0.57–0.59`).
   - **Independent confirmation is still pending:** Running the remaining 5 outer LOVO folds (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`) is required before making generalizable claims across sites.
