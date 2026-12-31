# Local execution guide — Ubuntu WSL
**Do not overwrite Desktop/SAFE-MedSAM or Ubuntu backup.** Extract the delivered ZIP in a new Windows Desktop directory named SAFE-MedSAM-V3, with the archive's SAFE-MedSAM folder inside. Do not merge. Commands below assume that exact extraction layout. If different, adjust only cd. All ML uses existing WSL Python (no venv recreation, reinstall or foundation download).

```bash
cd "/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM-V3/SAFE-MedSAM"
PY="$HOME/projects/MedSAM-TTA/medsam_env/bin/python"
test -x "$PY" || { echo "Existing Python missing"; exit 1; }
export SAFE_MEDSAM_MEDSAM_REPO="$HOME/projects/MedSAM-TTA/MedSAM"
export SAFE_MEDSAM_CHECKPOINT="$SAFE_MEDSAM_MEDSAM_REPO/work_dir/MedSAM/medsam_vit_b.pth"
export SAFE_MEDSAM_PROSTATE_CORRECTED_DIR="$HOME/projects/MedSAM-TTA/research_data/processed/prostate_corrected"
# Original raw data is read-only; corrected data must already exist with matching per-site filenames.
test -d "$SAFE_MEDSAM_PROSTATE_CORRECTED_DIR" || { echo "Corrected data missing; verify paths in configs/paths.py"; exit 1; }
"$PY" scripts/v3_pipeline.py preflight
"$PY" -m unittest discover -s tests -p 'test_v3_integrity_standalone.py' -v
"$PY" -m unittest discover -s tests -p 'test_v3_local_ml.py' -v
```

Preflight checks CUDA, package imports, available space >=12 GiB on project disk, foundation hash, preserved files, actual corrected source volume geometry and split isolation. Check physical Windows disk free and GPU via nvidia-smi separately; WSL virtual disk free is not actual SSD free. Do not automatically prepare/correct raw data if preflight fails; inspect existing dataset reports and corrected volumes. Existing source CSVs are remapped by basename/site under corrected root, not raw.

## Frozen historical protocol
Only launch expensive training after reviewing the preflight and local tests. These commands are explicitly manual. Log output to a new directory; never reuse original results. Run one site at a time.
```bash
set -o pipefail
mkdir -p runs/logs
"$PY" scripts/v3_pipeline.py frozen --run-id frozen-001 --sites BMC I2CVB RUNMC UCL 2>&1 | tee runs/logs/frozen-001.log
# Optional independent BIDMC reproduction, not used to choose V3:
# "$PY" scripts/v3_pipeline.py frozen --run-id reproduce-bidmc-001 --sites BIDMC
```
Completed sites are hash-checked and skipped. If interrupted, retain logs/partial files. Quarantine the affected incomplete SITE directory to a new name within runs/frozen/frozen-001 (never touch original checkpoints/results), then rerun that site with same run ID. Do not reuse unsealed legacy caches. Legacy runner may be memory heavy; on OOM stop and report, do not silently change frozen parameters or training budget.

## V3 experiments
Freeze all configs before target access. Run one site at a time to limit memory and disk:
```bash
for SITE in HK BIDMC BMC I2CVB RUNMC UCL; do
  "$PY" scripts/v3_pipeline.py prepare --run-id v3-001 --sites "$SITE" --epochs 12 || break
  "$PY" scripts/v3_pipeline.py train --run-id v3-001 --sites "$SITE" 2>&1 | tee "runs/logs/v3-001-${SITE}-train.log" || break
  "$PY" scripts/v3_pipeline.py calibrate --run-id v3-001 --sites "$SITE" 2>&1 | tee "runs/logs/v3-001-${SITE}-calibrate.log" || break
  "$PY" scripts/v3_pipeline.py infer --run-id v3-001 --baseline-run-id frozen-001 --sites "$SITE" 2>&1 | tee "runs/logs/v3-001-${SITE}-infer.log" || break
  "$PY" scripts/v3_pipeline.py evaluate --run-id v3-001 --sites "$SITE" || break
done
"$PY" scripts/v3_pipeline.py aggregate --run-id v3-001 --sites HK BIDMC BMC I2CVB RUNMC UCL
```
Artifacts: runs/v3/v3-001/SITE; predictions/<patient>/<method>.nii.gz; evaluation.json; cross_site_summary.json. Evaluation alone can be repeated from saved volumes without model inference. Deployment-only inference (separate directory): 
```bash
"$PY" scripts/v3_pipeline.py deploy --run-id v3-001 --baseline-run-id frozen-001 --sites HK
```
Do not deploy for clinical care. For real inaccessible-label test, arrange read-only isolated target image access (no target label mount/permissions) after source prep; run infer, then restore approved evaluation access. Do not rename/delete original label files.

## Resume, runtime and storage
V3 completed training checkpoint+selection files checked against source identity; calibration and patient outputs resume on verified markers. Unsealed checkpoint/cache fails loudly; preserve it in quarantine and regenerate, or new run ID. Epoch-level exact resume is not implemented. Original historical files protected. Each fp16 embedding ~2 MiB; estimate actual count x 2 MiB including source and target, plus predictions, checkpoint, logs and foundation. Cache duplicated across folds to prevent contamination. Six folds can exhaust SSD; after completion and verifying all outputs, independently back up then explicitly remove ONLY derived per-fold embeddings if needed, never historical/source datasets. Frozen completion marker excludes embeddings and V3 allows regeneration upon absent file+sidecar. Monitor disk with df -h . and physical Windows free space, GPU via nvidia-smi. Pipeline aborts cache generation below 2 GiB remaining. No 6 GB compliance claim until measured. Batch size 4 locator, 1 adapter, accumulation 4, AMP, per-volume reading. Calibration grid may take hours; run first full source stage and log actual elapsed wall time, per-patient infer seconds and peak bytes. Estimate total by measured seconds per slice/patient × remaining counts, not fabricated.
Do not change code after prepare (identity check fails). If a real defect is found, document patch, create new run ID and rerun affected source/calibration stages before any new targets. Keep old experimental records.
