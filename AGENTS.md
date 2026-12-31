# AGENTS.md — Coding Agent Instructions for SAFE-MedSAM

## 1. Authoritative Workspace & Paths
- **Authoritative Windows source workspace:** `C:\Users\SHARATH SACHIN S\Desktop\SAFE-MedSAM`
  *(Resolve dynamically in PowerShell via `Join-Path ([Environment]::GetFolderPath("Desktop")) "SAFE-MedSAM"` rather than hardcoding usernames or assuming OneDrive status.)*
- **Authoritative WSL source workspace:** `/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM`
- **Ubuntu read-only backup (DO NOT MODIFY/DELETE/OVERWRITE):** `/home/sharath_sachin_s/SAFE-MedSAM`
- **Upstream MedSAM repository (PRESERVE UNMODIFIED):** `/home/sharath_sachin_s/projects/MedSAM-TTA/MedSAM`
- **Existing Python virtual environment (DO NOT RECREATE):** `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env`
- **Exact Python executable:** `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python`
- **Pretrained MedSAM checkpoint (DO NOT RE-DOWNLOAD):** `/home/sharath_sachin_s/projects/MedSAM-TTA/MedSAM/work_dir/MedSAM/medsam_vit_b.pth`
- **Recommended Ubuntu storage for large datasets & cached embeddings:** `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/` (`raw/`, `processed/`, `embeddings/`)

## 2. Execution Rules (Windows + Ubuntu WSL)
- Antigravity edits files in the Windows Desktop workspace (`C:\Users\SHARATH SACHIN S\Desktop\SAFE-MedSAM`).
- **ALL PyTorch / GPU / ML scripts and tests MUST run inside Ubuntu WSL** using `/home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python`.
- Never use Windows Python for training or testing; never create a Windows venv; never reinstall PyTorch/CUDA.
- When invoking `wsl.exe` from Windows PowerShell, quote paths containing spaces (`"SHARATH SACHIN S"`) and strip `\r` line endings before piping scripts to `bash`.
- Verified environment (`medsam_env`): Python `3.11.18`, PyTorch `2.15.0+cu132`, CUDA `13.2`, GPU `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (6144 MiB VRAM), WSL RAM `7.4 GiB` + `2.0 GiB` swap, physical SSD `KBG60ZNV512G KIOXIA SSD` (`512 GB`, Windows `C:` `66.43 GB` free — note WSL `df -h /` reports a ~1007 GB virtual `ext4.vhdx` ceiling, NOT physical free space).
- Note on installed packages: `PyYAML` (`yaml`) and `pytest` are **not** installed in `medsam_env`. Use stdlib `unittest` for automated tests and Python/JSON configs (`configs/paths.py`), unless the user approves adding packages.

## 3. Coding & Research Conventions
- Use `configs/paths.py` (`get_paths()`) for all filesystem paths; support overrides via `SAFE_MEDSAM_*` env vars or `configs/local_paths.json` (gitignored).
- Never hardcode personal paths inside `src/`, `scripts/`, or `tests/`.
- Keep the pretrained MedSAM backbone frozen (`requires_grad=False`) unless explicitly implementing a deferred full fine-tuning baseline.
- Verify gradients reach adapter parameters during training and TTA (do not wrap adapter forward passes inside `torch.no_grad()`).
- **Strict data-leakage prevention:**
  - Split exclusively by patient ID (never split 2D slices of the same patient across splits).
  - Never use held-out target-vendor labels for training, TTA loss computation, step count selection, safety threshold calibration, or per-case acceptance decisions.
  - Clearly distinguish annotation-derived oracle bounding boxes from realistic/perturbed bounding-box prompts.
- **Honesty & verification rules:**
  - Never claim a test, training run, or metric passed unless executed after the final edit and observed in tool output.
  - Never present synthetic-data smoke tests as real medical imaging results.
  - Never commit restricted medical datasets, checkpoints (`.pth`), or credentials to Git.
