# ALL_FOLDS_EXPERIMENT_REPORT.md — Complete 5-Fold Outer LOVO + Separated `HK` Results

**Date:** 2026-12-23  
**Protocol:** [FROZEN_OUTER_FOLD_PROTOCOL.md](FROZEN_OUTER_FOLD_PROTOCOL.md) (frozen prior to running any outer fold)  
**Dataset:** SAML Multi-Site Prostate MRI (`116` validated patients, `31/31` visually verified affine corrections, whole-prostate binary `mask > 0`)  
**Evaluation Mode:** Strictly label-free `source_predicted` bounding boxes from each fold's own source-only `CoarseProstateUNet`.

> **Exploratory vs. Outer-Fold Disclosure:**  
> - `HK` (`12` patients) was extensively examined during V1/V2 development and is reported **separately as exploratory**.  
> - The `5` outer folds (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`; `n = 104` patients, `2,184` evaluated slices) are **independent per fold** (each fold trains from scratch without its held-out site), though they contributed source data during `HK` development and therefore are not completely untouched external cohorts.

---

## 1. 5-Fold Outer LOVO Aggregate Summary (`n = 104` Patients, `2,184` Eval Slices — `HK` Excluded)

| Method | Site-Macro 3D Dice | Patient-Weighted 3D Dice (SD) | Site-Macro IoU | Patient-Weighted HD95 (mm) | Mean Gain vs B1 | Site-Macro Rollback (Micro) | Pat. NT (`<0`) | Pat. NT (`<-0.005`) | Worst Site (Dice) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0** (MedSAM Zero-Shot) | `0.5969` | `0.6180` (`0.1763`) | `0.4489` | `34.674` | `-0.00110` | `0.0%` | `41.4%` | `38.5%` | `I2CVB` (`0.4480`) |
| **B1** (Source Adapter) | `0.6062` | `0.6191` (`0.1708`) | `0.4572` | `34.523` | `0.00000` | `0.0%` | — | — | `I2CVB` (`0.4421`) |
| **B2** (Entropy TTA) | `0.6103` | `0.6246` (`0.1740`) | `0.4623` | `34.042` | `+0.00555` | `0.0%` | `37.5%` | `17.3%` | `I2CVB` (`0.4440`) |
| **B3** (Consistency TTA) | **`0.6118`** | **`0.6290`** (`0.1747`) | **`0.4644`** | **`33.372`** | **`+0.00998`** | `0.0%` | `32.7%` | `22.1%` | `I2CVB` (**`0.4517`**) |
| **B4** (Combined Ungated) | `0.6117` | `0.6262` (`0.1744`) | `0.4640` | `33.883` | `+0.00714` | `0.0%` | `26.9%` | `13.5%` | `I2CVB` (`0.4442`) |
| **B5** (V1 Legacy Gate) | `0.6049` | `0.6185` (`0.1719`) | `0.4561` | `34.464` | `-0.00055` | `47.4%` | `62.5%` | `14.4%` | `I2CVB` (`0.4411`) |
| **B6** (Balanced V1 Gate) | `0.6049` | `0.6187` (`0.1720`) | `0.4561` | `34.451` | `-0.00039` | `50.9%` | `57.7%` | `12.5%` | `I2CVB` (`0.4409`) |
| **B7** (Catastrophe Only) | **`0.6118`** | `0.6263` (`0.1743`) | `0.4640` | `33.883` | `+0.00719` | `0.03%` | `26.9%` | `13.5%` | `I2CVB` (`0.4445`) |
| **B8** (Frozen V2 Gate) | `0.6117` | `0.6262` (`0.1743`) | `0.4639` | `33.900` | `+0.00715` | `12.3%` | **`24.0%`** | **`10.6%`** | `I2CVB` (`0.4441`) |

---

## 2. Per-Site Mean 3D Dice (`B0`–`B8`)

| Held-Out Site | Role | Patients | Eval Slices | `B0` | `B1` | `B2` | `B3` | `B4` | `B5` | `B6` | `B7` | `B8` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BIDMC`** | Outer LOVO | `12` | `191` | `0.5908` | **`0.6360`** | `0.6300` | `0.6166` | `0.6299` | `0.6334` | `0.6328` | `0.6299` | `0.6314` |
| **`BMC`** | Outer LOVO | `30` | `637` | `0.6464` | `0.6450` | `0.6475` | **`0.6592`** | `0.6500` | `0.6428` | `0.6434` | `0.6500` | `0.6507` |
| **`I2CVB`** | Outer LOVO | `19` | `699` | `0.4480` | `0.4421` | `0.4440` | **`0.4517`** | `0.4442` | `0.4411` | `0.4409` | `0.4445` | `0.4441` |
| **`RUNMC`** | Outer LOVO | `30` | `465` | **`0.7286`** | `0.7060` | `0.7204` | `0.7266` | `0.7221` | `0.7097` | `0.7102` | `0.7221` | `0.7219` |
| **`UCL`** | Outer LOVO | `13` | `192` | `0.5706` | `0.6017` | `0.6096` | `0.6051` | **`0.6124`** | `0.5975` | `0.5972` | **`0.6124`** | `0.6102` |
| *`HK`* | *Exploratory* | *`12`* | *`162`* | *`0.7564`* | *`0.7661`* | *`0.7703`* | *`0.7676`* | *`0.7694`* | *`0.7658`* | *`0.7657`* | *`0.7694`* | *`0.7694`* |

*(All CSV outputs stored under `results/all_folds/`: `all_patients_5folds_b0_b8.csv`, `all_patients_6sites_incl_hk_exploratory.csv`, `sitewise_b0_b8_summary.csv`, `macro_and_weighted_summary.csv`, `aggregate_statistics.json`. Figures under `results/figures/`: `all_folds_dice_comparison.png`, `sitewise_b0_b8_heatmap.png`, `paired_b8_comparisons_forest.png`, `risk_coverage_curves.png`, `negative_transfer_severity.png`.)*

---

## 3. Dataset Integrity & Harmonization Notes
- All `31/31` affine-corrected cases (`BMC_Case06` + `RUNMC_Case00..Case29`) were retained and visually verified (`CC = 1`).
- **`RUNMC_Case16`** (`312.94 mL` valid severe BPH with slight Z-FOV clipping) and **`RUNMC_Case08`** (`131.50 mL` BPH, slight Z-FOV clipping) were retained in primary `RUNMC` evaluation per frozen protocol.
- **`RUNMC_Case18`** (`[0, 2]` labels only; `L1` absent) was retained under whole-prostate binary harmonization (`mask > 0`).
- Zero difficult cases were excluded post-hoc.
