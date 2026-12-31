# V3 changelog — 22 Dec 2026

Original retained files: 288. No original protected file changed.

## Modified original files
- `README.md` — V3 entrypoint/status note.
- `scripts/calibrate_safety_v2.py` — safe weights_only=True checkpoint/cache deserialization.
- `scripts/eval_prostate_v2.py` — safe weights_only=True checkpoint/cache deserialization.
- `scripts/prepare_prostate_data.py` — safe weights_only=True checkpoint/cache deserialization.
- `scripts/run_outer_lovo_folds.py` — isolate frozen runner, no target label read in manifest, versioned calibration output, safe load.
- `scripts/train_prostate_adapter.py` — required run ID and no historical overwrite.
- `src/evaluation/benchmark.py` — safe weights_only=True checkpoint/cache deserialization.
- `src/models/dataset.py` — safe weights_only=True checkpoint/cache deserialization.
- `src/models/medsam_loader.py` — safe explicit foundation deserialization.
- `src/models/prostate_dataset.py` — safe weights_only=True checkpoint/cache deserialization.
- `src/models/trainer.py` — safe weights_only=True checkpoint/cache deserialization.

## New files
- `AUDIT_ISSUE_RESOLUTION.csv` — inventory, issue tracking or research/execution documentation.
- `CHECKPOINT_PROVENANCE_REPORT.md` — inventory, issue tracking or research/execution documentation.
- `DATA_LEAKAGE_VERIFICATION_REPORT.md` — inventory, issue tracking or research/execution documentation.
- `LOCAL_ANTIGRAVITY_EXECUTION_PROMPT.md` — inventory, issue tracking or research/execution documentation.
- `LOCAL_EXECUTION_GUIDE.md` — inventory, issue tracking or research/execution documentation.
- `V3_CHANGELOG.md` — inventory, issue tracking or research/execution documentation.
- `V3_EXPERIMENT_PROTOCOL.md` — inventory, issue tracking or research/execution documentation.
- `V3_REAUDIT_REPORT.md` — inventory, issue tracking or research/execution documentation.
- `V3_TECHNICAL_IMPLEMENTATION_REPORT.md` — inventory, issue tracking or research/execution documentation.
- `V3_TEST_REPORT.md` — inventory, issue tracking or research/execution documentation.
- `scripts/v3_pipeline.py` — versioned CLI.
- `src/v3/__init__.py` — new V3 module.
- `src/v3/data.py` — new V3 module.
- `src/v3/geometry.py` — new V3 module.
- `src/v3/integrity.py` — new V3 module.
- `src/v3/locator.py` — new V3 module.
- `src/v3/risk.py` — new V3 module.
- `src/v3/run.py` — new V3 module.
- `src/v3/train.py` — new V3 module.
- `src/v3/tta.py` — new V3 module.
- `tests/test_v3_integrity_standalone.py` — automated test.
- `tests/test_v3_local_ml.py` — automated test.
- `v3_baseline_inventory.json` — inventory, issue tracking or research/execution documentation.

Excluded unnecessary original .git/node_modules/bytecode/venv from deliverable; original archive untouched. No new trained weights or results generated.
