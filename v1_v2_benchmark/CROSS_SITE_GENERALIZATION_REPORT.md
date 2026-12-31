# CROSS_SITE_GENERALIZATION_REPORT.md — Cross-Scanner & Localization Shift Analysis

**Date:** 2026-12-23  
**Sites:** `5` outer LOVO folds (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`; `104` patients) + separated `HK` exploratory (`12` patients).

## 1. Site Heterogeneity Dominates Method Differences
Across held-out sites, mean 3D Dice spans a **`0.32`-point range** — from **`0.444` (`I2CVB`)** up to **`0.769` (`HK`, exploratory)** — whereas differences among `B1`–`B8` within any site are typically **`0.001–0.020`**:

| Site | Best Method (Dice) | `B0 -> B1` (Adapter) | `B1 -> B4` (TTA) | `B4 -> B8` (V2 Gate) | `B5` (V1) Rollback | `B8` (V2) Rollback | Dominant Failure Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`I2CVB`** (Worst) | `B3` (`0.4517`) | `-0.0059` | `+0.0021` | `-0.0001` | `51.1%` | `19.5%` | Severe upstream 2D box-locator shift (`HD95 ~40.5 mm`, `699` pred+ slices!) |
| **`UCL`** | `B4`/`B7` (`0.6124`) | **`+0.0311`** | `+0.0107` | `-0.0022` | `42.2%` | `16.2%` | Coarse locator under-/over-coverage (`HD95 ~45.0 mm`) |
| **`BIDMC`** | `B1` (`0.6360`) | **`+0.0452`** | `-0.0060` | **`+0.0015`** | `49.2%` | `11.0%` | Coil/contrast shift; TTA slightly regressed strong `B1`, partially rescued by `B8` |
| **`BMC`** | `B3` (`0.6592`) | `-0.0014` | `+0.0051` | **`+0.0007`** | `50.4%` | `8.8%` | False-positive apex/base boxes raising `HD95` to `~36.1 mm` |
| **`RUNMC`** | `B0` (`0.7286`) | `-0.0226` | **`+0.0161`** | `-0.0002` | `44.1%` | `6.2%` | `B1` source adapter overfit non-RUNMC intensity style; TTA recovered most of the gap |
| *`HK` (exploratory)* | *`B2` (`0.7703`)* | *`+0.0097`* | *`+0.0033`* | *`0.0000`* | *`25.3%`* | *`0.0%`* | *Endorectal coil artifact (`HK_Case41`: `0.609` vs `0.943` oracle)* |

## 2. Three Core Scientific Findings
1. **Upstream 2D Box Localization Is the #1 Bottleneck:** When each fold's source-only `CoarseProstateUNet` faces an unseen scanner (`I2CVB`: `699` predicted-positive slices vs `~200–400` real gland slices; `HD95 = 30–46 mm` across `BMC`, `I2CVB`, `RUNMC`, `UCL`), MedSAM is bounded by the erroneous box regardless of adapter or TTA quality.
2. **Source Adapter (`B1`) Does Not Universally Beat Zero-Shot (`B0`):** Across the 5 outer folds, `B1 - B0` is **non-significant** (`+0.00110` patient-weighted, `p = 0.7574`, `43` improved / `61` harmed; helped strongly on `BIDMC +0.0452` and `UCL +0.0311`, hurt on `RUNMC -0.0226` and `I2CVB -0.0059`).
3. **Prompt-Consistency TTA (`B3`) Is Surprisingly Strong Under Shifted Boxes:** On the 5 outer folds, `B3` achieved the **highest site-macro Dice (`0.6118`), highest patient-weighted Dice (`0.6290`), lowest HD95 (`33.372 mm`), and best worst-site Dice (`I2CVB: 0.4517`)** — likely because forcing invariance across box perturbations specifically combats noisy unseen-scanner bounding boxes!
