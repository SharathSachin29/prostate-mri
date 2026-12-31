# TARGET_LEAKAGE_AUDIT.md — 6-Fold Independence & Zero-Leakage Verification

**Date:** 2026-12-23  
**Result:** **`ALL_6_FOLDS_INDEPENDENT_AND_LEAKAGE_FREE: PASS`**

## 1. Automated Verification Across All 6 LOVO Folds
Verified directly on disk via SHA256 checkpoint hashing and split set-intersection assertions:

| Fold (`Held-Out`) | `source_train` | `source_val` | `target_test` | `cal_slices` (`source_pred`) | Adapter SHA256 (prefix) | Locator SHA256 (prefix) | `B8` `mean` | `B8` `thr_z` | Overlap / Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BIDMC`** | `89` | `15` | `12` | `226` | `ce30ed8f3276` | `7d984f20987c` | `0.29427` | `1.2688` | **0 / PASS** |
| **`BMC`** | `73` | `13` | `30` | `231` | `4d5d05436aa7` | `34ca9fc1e16c` | `0.29799` | `1.1522` | **0 / PASS** |
| **`I2CVB`** | `83` | `14` | `19` | `185` | `50263a3ad757` | `65bc4bd301c4` | `0.29722` | `1.3896` | **0 / PASS** |
| **`RUNMC`** | `73` | `13` | `30` | `214` | `1bf883fdf209` | `7a0ad8842d83` | `0.29496` | `1.1145` | **0 / PASS** |
| **`UCL`** | `88` | `15` | `13` | `245` | `8719dabe7a77` | `0d6de857f75a` | `0.29541` | `1.2012` | **0 / PASS** |
| *`HK` (exploratory)* | *`89`* | *`15`* | *`12`* | *`259`* | *`ecf1453d2998`* | *`e852cb8f8875`* | *`0.29887`* | *`1.3461`* | ***0 / PASS*** |

## 2. Verified Architectural & Procedural Guards
1. **Unique weights & calibration per fold:** All `6` adapter checkpoints and all `6` box-locator checkpoints have distinct SHA256 hashes. No `HK` checkpoint, box locator, or threshold was reused on any other site.
2. **Patient & site disjointness:** `p_tr & p_va = ∅`, `p_tr & p_te = ∅`, `p_va & p_te = ∅`, `target_site not in source_train/source_val`, and `target_site not in calibration_v2_{S}.json['source_predicted']['coverage']['site_slice_counts']`.
3. **Target masks excluded during inference & TTA:** `ProstateSliceDataset(..., include_mask=False)` enforced in `scripts/run_outer_lovo_folds.py`. Ground-truth NIfTI masks are loaded only after all predictions finish.
4. **Exact rollback & episodic state isolation across all `2,184` outer-fold slices:**
   - `BIDMC`: `209/209` rollbacks (`0.0` max abs diff), `191/191` episodic resets (`0.0`).
   - `BMC`: `724/724` rollbacks (`0.0`), `637/637` episodic resets (`0.0`).
   - `I2CVB`: `937/937` rollbacks (`0.0`), `699/699` episodic resets (`0.0`).
   - `RUNMC`: `450/450` rollbacks (`0.0`), `465/465` episodic resets (`0.0`).
   - `UCL`: `191/191` rollbacks (`0.0`), `192/192` episodic resets (`0.0`).
   - **Total: `2,511 / 2,511` rollbacks & `2,184 / 2,184` episodic resets verified bit-exact (`0.0`).**
