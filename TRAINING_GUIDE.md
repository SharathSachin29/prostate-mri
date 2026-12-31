# TRAINING_GUIDE.md — SAFE-MedSAM Training & Execution Guide

## 1. Environment & Paths
- **Python Executable (WSL):** `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python`
- **Desktop Workspace (WSL mount):** `/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM`
- **Raw Dataset Target Directory:** `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/raw/mnms`
- **Pretrained MedSAM Checkpoint:** `/home/sharath_sachin_s/projects/MedSAM-TTA/MedSAM/work_dir/MedSAM/medsam_vit_b.pth`

## 2. Step-by-Step Real M&Ms Execution Commands (Ubuntu WSL)

```bash
cd "/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM"
PY="/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python"

# 1. Inspect raw M&Ms files & CSV schema first
$PY scripts/prepare_data.py --inspect-only

# 2. Preprocess, cache frozen MedSAM embeddings (with physical disk budget guard),
#    and write 72/8/20 + leave-one-vendor-out split manifests
$PY scripts/prepare_data.py --seed 42

# 3. Real-data overfitting sanity check (first 8 slices, 5 epochs)
$PY scripts/train_source_adapter.py \
  --train-csv data/splits/mnms/random_72_8_20/train_slices.csv \
  --val-csv data/splits/mnms/random_72_8_20/val_slices.csv \
  --overfit-sanity 8 --epochs 5 --lr 1e-3 --output-dir checkpoints/sanity

# 4. Full source-domain adapter training (10 epochs, dim=64, lr=1e-4, accum=4)
$PY scripts/train_source_adapter.py \
  --train-csv data/splits/mnms/random_72_8_20/train_slices.csv \
  --val-csv data/splits/mnms/random_72_8_20/val_slices.csv \
  --epochs 10 --lr 1e-4 --grad-accum 4 --bottleneck-dim 64 --seed 42

# 5. Evaluate B0-B5 on untouched 20% test split (perturbed label-free prompt mode)
$PY scripts/evaluate.py \
  --test-csv data/splits/mnms/random_72_8_20/test_slices.csv \
  --val-csv data/splits/mnms/random_72_8_20/val_slices.csv \
  --adapter-ckpt checkpoints/adapter_best.pth \
  --prompt-mode perturbed

# 6. Launch Streamlit research prototype
$PY -m streamlit run app/app.py
```

## 3. Automated Test Suite
```bash
$PY -m unittest discover -s tests -p "test_*.py" -v
```
