# EXPERIMENT_RESULTS.md — SAFE-MedSAM Prostate MRI Experimental Results

**Date:** 2026-12-18  
**Active Target Fold:** Leave-One-Site-Out (`HK` held out, 12 unseen patients; `BIDMC`+`BMC`+`I2CVB`+`RUNMC`+`UCL` as 5 source sites, 104 patients: 89 `source_train` [1,439 slices] / 15 `source_val` [270 slices]).  
**Model:** Frozen `MedSAM ViT-B` (`93,735,472` params) + trainable `ResidualBottleneckAdapter(bottleneck_dim=64)` (`70,208` trainable params = `0.0748%`).

---

## 1. Source-Domain Training (`scripts/train_prostate_adapter.py`)
- **8-Slice Sanity Check:** `train_loss 0.1280 -> 0.0436`, `train_dice 0.9095 -> 0.9678`, `best_val_dice=0.8841`, `peak_alloc_mb=441.91 MiB`.
- **Full 5-Site Source Training (`lr=1e-4`, `grad_accum=4`, `AdamW`, `Dice+BCE`, `patience=5`, `seed=42`):**
  - Resumed cleanly from Epoch 2 -> early stopped at Epoch 9.
  - **Best Validation Dice:** **`0.93805`** at Epoch 4 (`train_loss 0.1035 -> 0.0636`, `train_dice 0.9204 -> 0.9515`).
  - **Peak GPU Memory:** `441.91 MiB` allocated (`472.0 MiB` reserved), `~80–94 s/epoch` once mask volumes cached in RAM.
  - **Checkpoints & Curves:** `checkpoints/adapter_best.pth`, `checkpoints/training_history.csv`, `results/figures/prostate_HK_training_curves.png`.

---

## 2. Site-Wise Validation vs. Held-Out Unseen Target (`scripts/eval_prostate_sites.py`)
| Site | Role | Patients | B0 Mean 3D Dice | B1 Mean 3D Dice |
| :--- | :--- | :---: | :---: | :---: |
| `BIDMC` | Source Val | 2 | `0.8992` | **`0.9377`** |
| `BMC` | Source Val | 4 | `0.9185` | **`0.9353`** |
| `I2CVB` | Source Val | 3 | `0.9132` | **`0.9481`** |
| `RUNMC` | Source Val | 4 | `0.9154` | **`0.9328`** |
| `UCL` | Source Val | 2 | `0.9032` | **`0.9438`** |
| `HK` | Unseen Target (Label-Free) | 12 | `0.7564` | **`0.7661`** |

---

## 3. Primary Evaluation: Label-Free Source-Predicted Box Protocol (`HK`, 12 Patients)
*(Prompts predicted solely by source-trained `CoarseProstateUNet`; zero target GT used for prompts, TTA, or safety calibration. `peak_gpu_vram_mb = 613.2 MiB`.)*

| Method | Mean 3D Dice | Std | Mean 3D IoU | Mean 3D HD95 (mm) | Gain vs B1 | Neg. Transfer Rate | Accept Rate | Rollback Rate | Failure AUROC | Slice Inf (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** (MedSAM Zero-Shot) | `0.7564` | `0.1132` | `0.6197` | `14.606` | `-0.0097` | `75.0%` | `100.0%` | `0.0%` | `0.500` | `0.0232` |
| **B1** (Source Adapter) | `0.7661` | `0.1120` | `0.6324` | `14.261` | `0.0000` | — | `100.0%` | `0.0%` | — | `0.0222` |
| **B2** (Entropy TTA) | **`0.7703`** | `0.1153` | **`0.6386`** | `14.102` | **`+0.0042`** | **`33.3%`** | `100.0%` | `0.0%` | **`0.700`** | `0.4376` |
| **B3** (Consistency TTA) | `0.7676` | `0.1077` | `0.6335` | **`13.706`** | `+0.0015` | `41.7%` | `100.0%` | `0.0%` | `0.563` | `0.4384` |
| **B4** (Combined TTA) | `0.7694` | `0.1153` | `0.6375` | `14.082` | `+0.0033` | `50.0%` | `100.0%` | `0.0%` | `0.575` | `0.4433` |
| **B5** (SAFE-MedSAM) | `0.7658` | `0.1151` | `0.6326` | `14.274` | `-0.0003` | `58.3%` | `74.2%` | `25.8%` | `0.450` | `0.4439` |

---

## 4. Separate Reference: Oracle-Prompt Upper Bound (`HK`, 12 Patients)
*(Explicitly separated: uses GT-derived bounding boxes as an upper-bound reference only. `peak_gpu_vram_mb = 615.2 MiB`.)*

| Method | Mean 3D Dice | Std | Mean 3D IoU | Mean 3D HD95 (mm) | Gain vs B1 | Neg. Transfer Rate | Accept Rate | Rollback Rate | Failure AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** (MedSAM Zero-Shot) | `0.9114` | `0.0155` | `0.8375` | `2.939` | `-0.0216` | `91.7%` | `100.0%` | `0.0%` | `0.500` |
| **B1** (Source Adapter) | **`0.9330`** | `0.0165` | **`0.8748`** | **`2.196`** | `0.0000` | — | `100.0%` | `0.0%` | — |
| **B2** (Entropy TTA) | `0.9199` | `0.0169` | `0.8522` | `2.683` | `-0.0130` | `91.7%` | `100.0%` | `0.0%` | `0.300` |
| **B3** (Consistency TTA) | `0.9301` | `0.0142` | `0.8696` | `2.336` | `-0.0029` | `75.0%` | `100.0%` | `0.0%` | `0.516` |
| **B4** (Combined TTA) | `0.9230` | `0.0167` | `0.8575` | `2.557` | `-0.0100` | `91.7%` | `100.0%` | `0.0%` | `0.259` |
| **B5** (SAFE-MedSAM) | `0.9273` | `0.0147` | `0.8648` | `2.368` | `-0.0057` | `91.7%` | `78.0%` | `22.0%` | `0.486` |

## 5. Key Scientific Insights
1. **Adapter Efficiency:** Training only `70,208` parameters (`0.0748%`) improves 3D Dice over zero-shot MedSAM across all 5 source sites and unseen `HK` (`0.7564 -> 0.7661` label-free; `0.9114 -> 0.9330` oracle).
2. **Localization Bottleneck under Domain Shift:** Visual failure inspection (`HK_Case41_z12.png`) reveals that `HK` scans acquired with an **endorectal coil** cause the source-trained `CoarseProstateUNet` box predictor to wrap both the coil and prostate (`0.609` Dice vs `0.933` under tight oracle boxes).
3. **Safety Gate Conservatism vs. Harm Mitigation:** Under oracle boxes, ungated TTA (`B4`) degrades strong `B1` predictions (`-0.0100`), and `B5`'s rollback (`22.0%` rolled back) recovers roughly half of that harm (`0.9230 -> 0.9273`). Under shifted label-free prompts, `quantile=0.90` source-calibrated thresholds (`max_post_entropy=0.00226`) were overly tight for `HK`, rejecting some helpful `B2`/`B4` updates (`25.8%` rollback).
