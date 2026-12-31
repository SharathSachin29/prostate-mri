# STATISTICAL_ANALYSIS_REPORT.md — Pre-Registered Primary & Secondary Comparisons (`n = 104`)

**Date:** 2026-12-23  
**Cohort:** `5` outer LOVO folds (`BIDMC`: 12, `BMC`: 30, `I2CVB`: 19, `RUNMC`: 30, `UCL`: 13; total **`n = 104` patients**, `2,184` slices; `HK` excluded as exploratory).  
**Uncertainty Method:** Patient-level paired `10,000`-resample bootstrap 95% CIs, paired Student's `t`-test, and Wilcoxon signed-rank test (exact site-macro differences reported alongside to account for site heterogeneity).

## 1. Pre-Registered Primary Comparison (`B8` vs. `B4`)
- **Mean paired difference (`B8 - B4`):** **`+0.00001`** 3D Dice (`median = 0.00000`, `std = 0.00263`, Cohen's `dz = +0.005`)
- **95% Bootstrap CI:** `[-0.00050, +0.00049]` | **95% t-CI:** `[-0.00050, +0.00052]`
- **p-values:** `paired t-test p = 0.9581`, `Wilcoxon p = 0.4400`
- **Patient counts:** `43` improved / `37` harmed / `24` unchanged
- **Site-macro difference:** `-0.00006` (`2` sites improved: `BIDMC +0.0015`, `BMC +0.0007`; `3` sites harmed: `I2CVB -0.0001`, `RUNMC -0.0002`, `UCL -0.0022`)
- **Conclusion:** **FAIL TO REJECT H0.** Frozen `B8` (`B8_drift_cov90`) does **not** achieve a statistically significant 3D Dice improvement over ungated combined TTA (`B4`).

## 2. Secondary Paired Comparisons (`n = 104` Outer-Fold Patients)

| Pair (`A - B`) | Mean Diff | Site-Macro Diff | Cohen's `dz` | 95% Bootstrap CI | Paired `t` p | Wilcoxon p | Patients (`+/- /=`) | Sites (`+/- /=`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B8 - B0`** | `+0.00826` | `+0.01478` | `+0.247` | `[+0.00207, +0.01495]` | **`0.0134`** | `0.0613` | `57 / 47 / 0` | `3 / 2 / 0` |
| **`B8 - B1`** | **`+0.00715`** | `+0.00550` | **`+0.616`** | **`[+0.00500, +0.00939]`** | **`<0.0001`** | **`<0.0001`** | **`79 / 25 / 0`** | `4 / 1 / 0` |
| **`B8 - B2`** | **`+0.00161`** | `+0.00136` | **`+0.342`** | **`[+0.00070, +0.00250]`** | **`0.0007`** | **`<0.0001`** | **`71 / 33 / 0`** | **`5 / 0 / 0`** |
| `B8 - B3` | `-0.00283` | `-0.00018` | `-0.156` | `[-0.00627, +0.00070]` | `0.1157` | `0.0545` | `43 / 61 / 0` | `2 / 3 / 0` |
| **`B8 - B5`** | **`+0.00771`** | `+0.00676` | **`+0.770`** | **`[+0.00585, +0.00967]`** | **`<0.0001`** | **`<0.0001`** | **`82 / 20 / 2`** | `4 / 1 / 0` |
| **`B8 - B6`** | **`+0.00754`** | `+0.00676` | **`+0.753`** | **`[+0.00571, +0.00953]`** | **`<0.0001`** | **`<0.0001`** | **`82 / 19 / 3`** | `4 / 1 / 0` |
| `B8 - B7` | `-0.00004` | `-0.00012` | `-0.015` | `[-0.00055, +0.00043]` | `0.8757` | `0.5478` | `42 / 37 / 25` | `2 / 3 / 0` |
| `B4 - B1` | `+0.00714` | `+0.00556` | `+0.587` | `[+0.00487, +0.00951]` | `<0.0001` | `<0.0001` | `76 / 28 / 0` | `4 / 1 / 0` |
| `B2 - B1` | `+0.00555` | `+0.00414` | `+0.443` | `[+0.00323, +0.00801]` | `<0.0001` | `0.0001` | `65 / 39 / 0` | `4 / 1 / 0` |
| `B1 - B0` | `+0.00110` | `+0.00928` | `+0.030` | `[-0.00575, +0.00815]` | `0.7574` | `0.7165` | `43 / 61 / 0` | `2 / 3 / 0` |

## 3. Pooled Slice-Level Candidate Harm Detection (`2,184` Slices, Pre-Rollback)
- **`cand_gain < -0.005` (`506` positive / `1,678` negative):**
  - `V1 (rel_fg + 1 - ppDice)`: AUROC **`0.4789`**, AUPRC `0.2195` (worse than chance!)
  - `B8 (adapter_l2_drift)`: AUROC **`0.5153`**, AUPRC `0.2364` (barely above chance)
  - **`entropy_delta (post - pre)` *(post-hoc comparison)***: AUROC **`0.5729`**, AUPRC **`0.2576`** (best signal across all `2,184` slices!)
- **`cand_gain < 0.0` (`667` positive / `1,517` negative):**
  - `V1 (rel_fg + 1 - ppDice)`: AUROC **`0.3865`**, AUPRC `0.2504` (strongly inverted!)
  - `B8 (adapter_l2_drift)`: AUROC **`0.5462`**, AUPRC **`0.3299`**
  - `entropy_delta (post - pre)`: AUROC **`0.5472`**, AUPRC `0.3139`
