# SAFETY_GATE_GENERALIZATION_REPORT.md — Safety Gate Generalization & Final Research Verdict

**Date:** 2026-12-23  
**Primary Cohort:** `5` outer LOVO folds (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`; `n = 104` patients, `2,184` slices; `HK` reported separately as exploratory).

---

## 1. Safety Gate Behavior Across All 5 Outer Folds

- **V1 (`B5`) and Balanced V1 (`B6`) consistently hurt TTA:** Conjunctive 5-rule `AND` gating triggered **`47.4%`** (`B5`) and **`50.9%`** (`B6`) site-macro rollbacks, pushing patient-level negative transfer up to **`62.5%`** (`B5`) and **`57.7%`** (`B6`) and erasing **all** adaptation gains (`B5: -0.00055`, `B6: -0.00039` vs `B1`).
- **Hard Catastrophe Guards (`B7`) are harmless and catch genuine failures:** `B7` triggered a real catastrophe rollback on `I2CVB` (`0.14%` of `I2CVB` slices), lifting `I2CVB` from `0.4442 -> 0.4445` (`+0.0003`) while achieving **`0.0%` false rejections** on the other 4 sites (`site-macro Dice = 0.6118`, tying `B3`).
- **Frozen V2 (`B8_drift_cov90`) triggered meaningful rollbacks (`6.2%–19.5%`, mean `12.3%`):**
  - **Reduced patient negative transfer rate** (`<0.0`: `26.9% -> 24.0%`; `<-0.005`: **`13.5% -> 10.6%`**), outperforming `B4` on `BIDMC` (`+0.0015`) and `BMC` (`+0.0007`), while slightly trailing `B4` on `UCL` (`-0.0022`), `RUNMC` (`-0.0002`), and `I2CVB` (`-0.0001`).
  - **Overall 3D Dice was statistically identical to `B4` (`+0.00001`, `p = 0.9581`) and `B7` (`-0.00004`, `p = 0.8757`).**
- **Crucial Post-Hoc Discovery (NOT retuned!):** On the `2,184` outer-fold slices (`results/figures/risk_coverage_curves.png`), **`entropy_delta (post_entropy - pre_entropy)`** monotonically dominated both `V1` and `adapter_l2_drift` at **every** coverage level from `50%` to `95%` (at `50%` coverage: `+0.00295` slice gain and `18.7%` harm rate vs `B8`: `+0.00075` / `21.8%` and `V1`: `+0.00013` / `24.8%`; `AUROC_<-0.005 = 0.5729` vs `B8` `0.5153` vs `V1` `0.4789`). This makes `entropy_delta` a strong, principled hypothesis for future **external** dataset evaluation (e.g., M&Ms cardiac MRI), **without** claiming it as a pre-registered win here.

---

## 2. Honest Final Research Verdict (All 10 Questions Answered Directly)

| # | Research Question | Honest Answer | Verified Evidence (`n = 104` Outer LOVO Patients) |
| :-: | :--- | :---: | :--- |
| 1 | **Does `B8` outperform frozen MedSAM (`B0`)?** | **YES (modestly, t-test significant)** | `B8 - B0 = +0.00826` (`CI [+0.00207, +0.01495]`, `t p = 0.0134`, `Wilcoxon p = 0.0613`, site-macro `+0.01478`, `3/5` sites improved) |
| 2 | **Does `B8` outperform source-trained adapter (`B1`)?** | **YES (strongly significant)** | `B8 - B1 = +0.00715` (`CI [+0.00500, +0.00939]`, `p < 0.0001`, `79/25` patients, `4/5` sites improved) |
| 3 | **Does `B8` outperform entropy-only TTA (`B2`)?** | **YES (small, consistent)** | `B8 - B2 = +0.00161` (`CI [+0.00070, +0.00250]`, `p = 0.0007`, **`5/5` sites improved**) |
| 4 | **Does `B8` outperform ungated combined TTA (`B4`)?** | **NO (primary endpoint null)** | `B8 - B4 = +0.00001` (`CI [-0.00050, +0.00049]`, `t p = 0.9581`, `Wilcoxon p = 0.4400`, `2/5` sites improved) |
| 5 | **Does `B8` reduce negative transfer?** | **Slightly (vs `B4`); Dramatically (vs `B5`/`B6`)** | Patient NT `<0`: `B8 = 24.0%` vs `B4 = 26.9%` vs `B5 = 62.5%`; Material NT `<-0.005`: `B8 = 10.6%` vs `B4 = 13.5%` |
| 6 | **Does `B8` detect harmful adaptation better than random ranking?** | **Barely / Weakly** | `B8` (`adapter_l2_drift`): `AUROC_<-0.005 = 0.5153`, `AUROC_<0 = 0.5462` *(vs `V1` inverted `0.4789`/`0.3865`; post-hoc `entropy_delta = 0.5729`/`0.5472`)* |
| 7 | **Does `B8` improve worst-site performance?** | **NO** | Worst site `I2CVB`: `B8 = 0.4441` vs `B4 = 0.4442`, `B7 = 0.4445`, `B3 = 0.4517` |
| 8 | **Is the `B8` risk gate useful beyond hard catastrophe guards (`B7`)?** | **NO on 3D Dice** | `B8 - B7 = -0.00004` (`p = 0.8757`); `B7` retained slightly higher Dice/worst-site with `0.03%` rollbacks |
| 9 | **Which claims are supported by statistical evidence?** | **3 clear supported claims** | (a) Replacing V1's conjunctive `AND` gate with V2 (`B7`/`B8`) eliminates massive harmful over-rejection (`B8 - B5 = +0.00771`, `p < 0.0001`); (b) Label-free adapter TTA (`B3`/`B4`/`B7`/`B8`) improves over `B1` (`+0.0071–0.0100`, `p < 0.0001`); (c) `B8` marginally beats `B2` across all `5/5` sites (`p = 0.0007`) |
| 10 | **What limitations remain before publication?** | **4 key gaps** | (a) Upstream 2D box-locator shift (`I2CVB` `0.44`, `HD95 = 30–46 mm`); (b) Weak label-free harm predictor (`entropy_delta` requires external validation); (c) All `5` outer sites contributed source data during `HK` dev; (d) `M&Ms` cardiac MRI, `nnU-Net`, and full fine-tuning baselines remain deferred |
