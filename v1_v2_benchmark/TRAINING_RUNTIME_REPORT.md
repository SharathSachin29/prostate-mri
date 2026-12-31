# TRAINING_RUNTIME_REPORT.md — Hardware, Memory, Runtime & Reproducibility Audit

**Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6143.5 MiB`), `16 GB` RAM, Ubuntu WSL, `medsam_env` (`Python 3.11.18`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`).  
**Physical Storage:** `C:` free space remained **`82.3–92.3 GB`** throughout execution (`3.7 GB` total cached `float16` MedSAM embeddings across `6` sites).

## 1. Per-Fold Runtime & Resource Telemetry

| Fold | `best_val_dice` | New Embeddings | Locator (s) | Manifest/Cache (s) | Adapter Train (s) | Calibration (s) | Eval `B0`–`B8` (s) | Eval Peak VRAM (MiB) | `B0` Inf (s/sl) | Comb. TTA (s/sl) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BIDMC`** | `0.9339` | `19` | *reused* | `91.39` | `1172.39` | `167.47` | `513.53` | `615.1` | `0.0196` | `0.3726` |
| **`BMC`** | `0.9401` | `275` | `144.33` | `186.40` | `2470.77` | `157.22` | `1401.68` | `615.1` | `0.0204` | `0.4199` |
| **`I2CVB`** | `0.9289` | `294` | `132.38` | `190.20` | `748.92` | `124.38` | `1997.88` | `615.1` | `0.0223` | `0.4637` |
| **`RUNMC`** | `0.9293` | `0` | *reused* | `81.13` | *resumed* | *resumed* | `1141.35` | `615.1` | `0.0325` | `0.5485` |
| **`UCL`** | `0.9322` | `41` | *reused* | `89.26` | `635.32` | `155.54` | `398.18` | `615.1` | `0.0213` | `0.4102` |

*(Training peak allocated VRAM: **`443.78 MiB`** across all folds. On `UCL`, restarting from saved Epoch 3 `adapter_last.pth` cleared the PyTorch allocator pool retained from box-locator training, cutting `peak_reserved_mb` from `5382 MiB` to **`1152 MiB`** and speeding up epochs **22×**: `1827s → 82s/epoch`! Note: future multi-fold runs should run box-locator training in a separate subprocess to prevent WDDM VRAM paging.)*

## 2. Reproducibility & Verification Summary
- **All-6-fold leakage & checkpoint-hash audit:** `ALL_6_FOLDS_INDEPENDENT_AND_LEAKAGE_FREE: PASS`.
- **Unit & API tests (`tests/test_safety_v2.py` + `tests/test_backend_api.py`):** **`13 / 13` PASSED (`27.05s`)** after backend/frontend integration.
- **Frontend build (`frontend/`):** `npm.cmd run lint` (`tsc --noEmit`) **PASS**; `npm.cmd run build` (`tsc -b && vite build`) **PASS** (`16.39s`).
- **Exact commands to reproduce:**
  ```bash
  cd "/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM"
  /home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python -u scripts/run_outer_lovo_folds.py --sites BIDMC BMC I2CVB RUNMC UCL
  /home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python scripts/aggregate_all_folds.py
  ```
- **Exact command to launch prototype UI:**
  - Backend (WSL): `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
  - Frontend (Windows PowerShell): `Set-Location "C:\Users\SHARATH SACHIN S\Desktop\SAFE-MedSAM\frontend"; npm.cmd run dev -- --host 127.0.0.1 --port 5173`
