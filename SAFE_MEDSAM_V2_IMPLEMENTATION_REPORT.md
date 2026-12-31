# SAFE_MEDSAM_V2_IMPLEMENTATION_REPORT.md — Implementation, Calibration, Testing & Deliverables

**Date:** 2026-12-21  
**Project:** SAFE-MedSAM (`22AIE213`, Problem ID `MD4`, Team `51`)  
**Calibration Version:** `safe_medsam_v2.0` (`configs/calibration_v2_HK.json`)

---

## 1. Preservation & Isolation Verification

All original work was preserved completely untouched:
- Existing V1 `src/safety/gate.py`, `src/adaptation/tta.py`, `src/evaluation/metrics.py`, and `scripts/eval_prostate.py` remain unchanged.
- Existing trained checkpoints (`checkpoints/adapter_best.pth`, `checkpoints/prostate_HK/adapter_best.pth`, `checkpoints/box_locator_HK.pth`) were reused without retraining.
- Existing V1 benchmark outputs (`results/metrics/prostate_HK_label_free/`, `results/metrics/prostate_HK_oracle_upper_bound/`) and raw prostate NIfTI files (`/home/sharath_sachin_s/SAFE-MedSAM/data/raw/prostate/`) were **never** modified or overwritten.
- The remaining 5 outer LOVO folds (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`) were **not** executed.

---

## 2. Newly Created & Modified Files

### Newly Created Files
| File | Purpose |
| :--- | :--- |
| `src/safety/gate_v2.py` | Balanced patient/site weighting, `assert_target_excluded`, `SafetyIndicatorsV2`, `B6` balanced V1 calibration, `B7` `CatastropheGuardGate`, `B8` `RiskAwareSafetyGateV2` |
| `src/evaluation/metrics_v2.py` | Separated candidate-harm AUROC/AUPRC vs final outcome, micro/macro rollback, false-accept/false-reject rates, harm severity, patient-clustered bootstrap correlations, paired bootstrap CIs |
| `scripts/verify_remaining_affines.py` | Generated tri-planar overlays & 2 contact sheets for all 24 uninspected `RUNMC` cases + `Case18` re-audit |
| `scripts/calibrate_safety_v2.py` | Full balanced source-only calibration (`259` `source_predicted` + `270` `perturbed_oracle` slices), 5-site LOSO internal CV, and frozen config writer |
| `scripts/eval_prostate_v2.py` | Single frozen exploratory `HK` evaluation of `B6`, `B7`, `B8` (reusing cached embeddings, zero leakage) |
| `tests/test_safety_v2.py` | 10 unit tests covering coverage, target exclusion, balanced weights, empty-mask context, non-finite handling, rollback, AUROC direction, denominators, and clustered bootstrap |
| `configs/calibration_v2_HK.json` | Frozen source-calibrated V2 config (`B6`, `B7`, `B8_drift_cov90` + full coverage metadata) |
| `results/metrics/v2_source_calibration/cached_source_val_features.json` | Reproducible extracted `source_val` feature tables (`259` + `270` slices) |
| `results/metrics/v2_source_calibration/source_val_calibration_results.json` | Full 5-site LOSO internal validation & feature stability JSON |
| `results/metrics/prostate_HK_v2_exploratory/v2_exploratory_summary.json` | Frozen exploratory `HK` V2 comparison metrics & paired bootstrap CIs |
| `results/metrics/prostate_HK_v2_exploratory/per_patient_3d_v2.csv` | Patient-level 3D Dice/IoU/HD95 for `B0`, `B1`, `B4`, `B6`, `B7`, `B8` |
| `results/prostate_diagnosis/overlays_v2/` | `25` tri-planar PNG overlays + `contact_sheet_part1_12cases.png` + `contact_sheet_part2_12cases.png` |
| `results/prostate_diagnosis/remaining_24_plus_case18_audit.json` | Connected-component & zonal label volume summary for all 25 visually audited cases |
| `SOURCE_VALIDATION_CALIBRATION_REPORT.md` | Full source-only calibration & LOSO internal CV report |
| `SAFETY_GATE_V1_V2_COMPARISON.md` | V1 vs V2 comparison on exploratory `HK` fold with paired CIs |
| `AFFINE_VISUAL_VERIFICATION_REPORT.md` | Complete `31/31` visual verification report incl. `RUNMC_Case16` & `Case18` |
| `SAFE_MEDSAM_V2_IMPLEMENTATION_REPORT.md` | This summary report |

### Modified Files (Minimal, Backwards-Compatible Only)
| File | Change |
| :--- | :--- |
| `backend/schemas.py` | Added `"B6" | "B7" | "B8"` to `SegmentationRequest.method`; added optional `risk_score` & `calibration_version` to `SafetyDecisionSchema` |
| `backend/service.py` | Registered `B6`–`B8` in `get_models()`, added V2 execution path reading `configs/calibration_v2_HK.json`, exposed `v2_exploratory_summary.json` in `get_metrics_overview()` |
| `frontend/src/types/api.ts` | Extended `MethodId` and optional `SafetyDecisionSchema` fields |
| `frontend/src/pages/SegmentationStudioPage.tsx` | Added `B6`, `B7`, `B8` selector options (default `B8`) and safety decision readout card (`status`, `rollback`, `risk_score`, `calibration_version`, `reasons`) |
| `LIMITATIONS.md` | Updated with V2 findings, cross-site heterogeneity, `RUNMC_Case16`/`Case18` notes, and exploratory `HK` caveat |

---

## 3. Test Execution Report

### Python Unit & Regression Suite (`medsam_env`, WSL)
Command:
```bash
/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```
Result: **`Ran 26 tests in 278.060s — OK`** (`16` existing regression tests + `10` new V2 tests in `tests/test_safety_v2.py`).

Verified behaviors include:
- Calibration site coverage (`5` source sites), patient coverage (`15` patients), and equal site/patient weights (`0.20/site`, `0.05/patient` for 4-patient `BMC`).
- Hard `AssertionError` target exclusion (`assert_target_excluded` blocks `HK` site or `HK_*` patient leaks).
- Weighted quantile determinism.
- Context-aware empty-mask handling (legitimate empty-to-empty passes `B7`; non-empty-to-empty triggers `catastrophic_empty_collapse`).
- Non-finite output, non-finite loss, and invalid adapter parameter guards.
- Exact weight/optimizer/mask rollback (`0.0` max abs diff across `45/45` V2 rollbacks & `162/162` episodic checks on `HK`).
- AUROC/AUPRC direction (`1.0` perfect, `0.0` inverted, `None` single-class) and separated candidate/final denominators.
- Patient-clustered bootstrap correlation.
- End-to-end FastAPI, Streamlit startup, MedSAM loader (`4888` fg pixels on demo), trainer smoke test, and preprocessing checks.

### Frontend TypeScript & Production Build
Command (`frontend/`):
```powershell
npm.cmd run lint; npm.cmd run build
```
Result: **`tsc --noEmit` PASS**, **`tsc -b && vite build` PASS** (`2195 modules transformed`, `built in 23.12s`).

---

## 4. Separation of Evidence Levels

| Claim Type | Current Status | Supporting Evidence |
| :--- | :--- | :--- |
| **Implementation Correctness** | **Verified** | `26/26` tests pass; `0.0` rollback & episodic drift; `31/31` affine overlays inspected (`CC = 1`); frontend builds cleanly |
| **Source-Only Generalization** | **Demonstrated for eliminating V1 over-rejection; weak for subtle harm detection** | `B6_q90` cuts gain `+0.00875 -> +0.00389` (`35.9%` rb); `B7` keeps `+0.00875` (`0%` rb); `B8_drift_cov90` keeps `+0.00864` (`12.4%` rb); `logreg_l2` overfits (`OOF AUROC = 0.3685`) |
| **Exploratory `HK` Performance** | **Recovers V1 harm; ties `B4`/`B7`** | `B8: 0.7694` vs `B5: 0.7658` / `B6: 0.7657` (`B8 - B6 = +0.00374, p = 0.0180`); `B8 - B0 = +0.01303` (`11/12` improved, `p = 0.0049`); `0` rollbacks on `HK` |
| **Independently Validated Research Claim** | **Not yet established** | Requires running the 5 remaining untouched outer LOVO folds (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`) |

---

## 5. Remaining Scientific Blockers
1. **Unrun 5 outer LOVO folds** (`BIDMC`, `BMC`, `I2CVB`, `RUNMC`, `UCL`) — awaiting your explicit approval.
2. **Weak label-free predictor of subtle harm:** No single indicator achieved strong cross-site discrimination on `source_val` (`AUROC_005 = 0.49–0.52`). Multi-feature models overfit `n = 15` patients.
3. **Upstream 2D localization bottleneck:** `box_iou` explains `~87%` of `B1` Dice variance (`r = +0.9319`); endorectal coil scans (`HK_Case41`) severely degrade source-predicted box quality.
4. **M&Ms cardiac MRI dataset** not yet locally accessible (deferred).
