# DATASET_GUIDE.md — M&Ms Dataset Acquisition & Preprocessing Guide

## 1. Primary Dataset: M&Ms (MICCAI 2020 Challenge)
- **Full Name:** Multi-Centre, Multi-Vendor and Multi-Disease Cardiac Image Segmentation Challenge (M&Ms)
- **Official Portal:** <https://www.ub.edu/mnms/>
- **Secondary / Sequel Dataset (if accessible & needed):** M&Ms-2 — <https://www.ub.edu/mnms-2/>
- **License / Terms:** Open-access for academic, scientific benchmarking, and non-commercial research use under the challenge data-sharing agreement. Do **not** redistribute raw patient scans or upload them to GitHub.

## 2. Dataset Characteristics
- **Total Subjects:** ~375 cardiac MRI cases collected across 6 clinical centers (Spain, Germany, Canada).
- **Scanner Vendors (4):** Siemens, Philips, General Electric (GE), Canon (labeled Vendors A, B, C, D in challenge metadata).
- **File Format:** Compressed NIfTI (`.nii.gz`) cine short-axis CMR volumes (`*_sa.nii.gz`) and corresponding manual annotations (`*_sa_gt.nii.gz`) at End-Diastole (ED) and End-Systole (ES) cardiac phases.
- **Metadata Files:** `mnms_dataset_info.csv` (patient ID, vendor, center, ED/ES frame indices) and `mnms_pathologies_info.csv`.
- **Segmentation Classes (verify exact integer labels upon download):**
  - `0`: Background
  - `1`: Left Ventricular (LV) Cavity (blood pool)
  - `2`: Left Ventricular (LV) Myocardium
  - `3`: Right Ventricular (RV) Cavity
- **Estimated Storage Requirement:** Several GB for raw NIfTI volumes; cached `(256, 64, 64)` `float16` MedSAM embeddings require **`2.0 MiB` per slice** (e.g., 5,000 slices ≈ `10.25 GB`).
  - **Recommended Storage Path (WSL native ext4 for I/O speed):** `/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/raw/mnms/`
  - **Physical Disk Constraint:** Physical SSD (`KBG60ZNV512G KIOXIA SSD`, 512 GB) has **`66.43 GB` free** on Windows `C:` (WSL's `935 GB` figure is only the virtual `ext4.vhdx` ceiling, not physical capacity). Always run `estimate_embedding_cache_bytes()` and keep at least `10 GB` physical free headroom.

## 3. Manual Registration & Download Steps (User Action Required)
Because M&Ms requires accepting the challenge terms / registration via the official portal (and your network has had timeouts), follow these steps:
1. Visit **<https://www.ub.edu/mnms/>** in your browser.
2. Complete the dataset access / registration form and accept the non-commercial academic license terms.
3. Obtain the official download archive link(s) provided after registration (e.g., official portal archive or hosted folder such as the challenge's official link).
4. **Resumable download in Ubuntu WSL** (prevents timeout loss; store on fast Ubuntu ext4):
   ```bash
   mkdir -p /home/sharath_sachin_s/projects/MedSAM-TTA/research_data/raw/mnms
   cd /home/sharath_sachin_s/projects/MedSAM-TTA/research_data/raw/mnms
   # For direct HTTP/HTTPS URLs, use curl -C - -L -O "<URL>" or wget -c "<URL>"
   ```
5. Once downloaded and extracted, notify the agent with the archive/folder path so we can immediately verify `mnms_dataset_info.csv`, integer label IDs, voxel spacings, and run patient/vendor-isolated preprocessing.

## 4. Secondary Dataset (Deferred Scope)
- **Public Multi-Site Prostate MRI:** Retained as a later-phase extension if time permits after completing the primary M&Ms cross-vendor pipeline and evaluation.
