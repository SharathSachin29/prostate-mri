# V3 test report — actual host execution
22 Dec 2026. Commands run in the separate V3 copy, **not local WSL ML environment**.
- python -m unittest discover -s tests -p test_v3_integrity_standalone.py -v: **16/16 PASS** (standard-library only).
- AST parse all 66 Python files: **66/66 parsed**, not runtime import verification.
- Original ZIP rehashed equal to immutable inventory. 203 protected files SHA-256 matched, zero changed.
- Original project AGENTS.md requires all PyTorch/ML tests in existing WSL; no torch, nibabel, scikit-image, real MRI, checkpoint or CUDA in this host. No ML training or inference was attempted. No fabricated V3 metric.

## Exact test output
```
test_2p5d_edge (test_v3_integrity_standalone.V3Integrity.test_2p5d_edge) ... ok
test_baseline_protection (test_v3_integrity_standalone.V3Integrity.test_baseline_protection) ... ok
test_gate_risk_direction (test_v3_integrity_standalone.V3Integrity.test_gate_risk_direction) ... ok
test_immutable_config (test_v3_integrity_standalone.V3Integrity.test_immutable_config) ... ok
test_inference_has_no_label_read_calls (test_v3_integrity_standalone.V3Integrity.test_inference_has_no_label_read_calls) ... ok
test_matched_coverage (test_v3_integrity_standalone.V3Integrity.test_matched_coverage) ... ok
test_noncolliding_variants (test_v3_integrity_standalone.V3Integrity.test_noncolliding_variants) ... ok
test_provenance_missing_and_tamper (test_v3_integrity_standalone.V3Integrity.test_provenance_missing_and_tamper) ... ok
test_recovery_rejects_background_and_edges (test_v3_integrity_standalone.V3Integrity.test_recovery_rejects_background_and_edges) ... ok
test_recovery_single_gap (test_v3_integrity_standalone.V3Integrity.test_recovery_single_gap) ... ok
test_source_calibration_leakage (test_v3_integrity_standalone.V3Integrity.test_source_calibration_leakage) ... ok
test_split_image_overlap (test_v3_integrity_standalone.V3Integrity.test_split_image_overlap) ... ok
test_split_patient_overlap (test_v3_integrity_standalone.V3Integrity.test_split_patient_overlap) ... ok
test_split_site_overlap (test_v3_integrity_standalone.V3Integrity.test_split_site_overlap) ... ok
test_split_valid (test_v3_integrity_standalone.V3Integrity.test_split_valid) ... ok
test_target_schema_no_label (test_v3_integrity_standalone.V3Integrity.test_target_schema_no_label) ... ok

----------------------------------------------------------------------
Ran 16 tests in 0.066s

OK
```

## Pending local tests
tests/test_v3_local_ml.py: 2.5D network shape; ROI entropy; synthetic adapter gradient and rollback/episodic isolation; empty masks, physical-spacing HD95; original orientation persistence; synthetic source risk fit; synthetic target inference with no evaluation-label manifest. These are not yet executed. Run the original PyTorch tests additionally using the existing WSL environment; historical test scripts may require actual dataset and paths. Verify real foundation safe deserialization, actual model frozen gradients/buffers, adapter restoration, calibration, full inference without labels, 6 GB peak, source validation, 4 frozen outer folds, 6 V3 folds. Test failure is a blocker, not an invitation to weaken tests.
