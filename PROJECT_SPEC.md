# PROJECT_SPEC.md — SAFE-MedSAM Research Specification

## 1. Administrative Metadata
- **Project:** SAFE-MedSAM
- **Problem ID:** MD4 — *Segment Anything for Medicine Across Hospitals: Test-Time Adaptation (Label-Free) of MedSAM to New Scanners*
- **Title:** SAFE-MedSAM — Safety-Aware Label-Free Test-Time Adaptation of Medical Segmentation Foundation Models Across Unseen Hospital Scanners
- **Course:** 22AIE213 — Machine Learning Capstone (Amrita Vishwa Vidyapeetham, Chennai Campus)
- **Student:** S SHARATH SACHIN S (`CH.SC.U4AIE25071`), Team 51 (Single member)
- **Internal Completion Target:** 28 December 2026 | **Hard Deadline:** Before 31 December 2026

## 2. Research Problem & Core Hypothesis
Medical segmentation foundation models (e.g., MedSAM ViT-B) degrade under cross-scanner domain shifts (vendor differences, intensity profiles, SNR, voxel spacing, acquisition protocols). Label-free test-time adaptation (TTA) adapts model parameters on unlabeled target scans, but unconstrained TTA can cause negative transfer, empty/all-foreground mask collapse, or overconfident errors.

**Hypothesis:** Combining parameter-efficient residual feature adapters on frozen MedSAM image embeddings with episodic label-free TTA (entropy minimization + prompt consistency) and a calibrated **safety-aware acceptance/rollback gate** improves cross-vendor cardiac MRI segmentation robustness while curbing negative transfer.

## 3. Target Architecture (RTX 3050 6 GB Feasible)
```text
Cardiac MRI Slice (H x W) -> RGB 1024x1024 [0, 1]
        |
        v
Frozen MedSAM ViT-B Image Encoder -> Image Embeddings (B, 256, 64, 64)
        |
        v
Trainable Lightweight Residual Feature Adapter (on 256-ch embeddings)
        |
        v
MedSAM Prompt Encoder + Mask Decoder (frozen weights, differentiable wrt adapter)
        |
        v
Low-res Logits (B, 1, 256, 256) -> Bilinear Upsample -> Sigmoid Probabilities
        |
        v
Episodic Label-Free TTA (L_entropy + L_prompt_consistency)
        |
        v
Safety Gate -> Pass: Accept adapted prediction | Fail: Rollback adapter + return pre-adaptation prediction
```
- **Why embedding-space residual adapters:** The ViT-B image encoder accounts for the vast majority of activations and compute. Operating lightweight adapters on the `(256, 64, 64)` embedding space keeps VRAM comfortably within 6 GB, enables caching frozen source-domain image embeddings during supervised source training, and allows fast episodic snapshots/rollbacks during TTA.

## 4. Datasets & Splits
- **Primary dataset:** M&Ms (Multi-Centre, Multi-Vendor and Multi-Disease Cardiac MRI Segmentation Challenge, MICCAI 2020) — 4 scanner vendors (Siemens, Philips, GE, Canon), 3 foreground classes (LV cavity, LV myocardium, RV cavity).
- **Secondary / Deferred if time-constrained:** M&Ms-2 and multi-site prostate MRI.
- **Evaluation protocol:** Leave-one-vendor-out (source vendors split at patient level into train/val; unseen target vendor held out strictly for evaluation).

## 5. Baselines & Proposed Methods
- **B0:** Pretrained MedSAM ViT-B zero-shot.
- **B1:** Source-trained MedSAM adapters (no TTA).
- **B2:** Entropy-only TTA.
- **B3:** Prompt-consistency-only TTA.
- **B4:** Combined entropy + prompt-consistency TTA (no safety gate).
- **B5:** Proposed SAFE-MedSAM (B4 + safety gate and exact adapter/optimizer rollback).
- **Deferred (documented if outside initial timeline):** Full fine-tuned MedSAM, nnU-Net.

## 6. Evaluation Metrics
- 3D volume-level (where reconstructed) and patient-level **Dice Similarity Coefficient (DSC)** and **95th-percentile Hausdorff Distance (HD95)** using physical voxel spacing from NIfTI headers (never report 2D slice HD95 as 3D volumetric HD95).
- **Adaptation gain**, **negative-transfer rate**, **paired harm analysis**, **safety acceptance rate**, **rollback rate**, **failure-detection AUROC** (when both classes exist), **runtime**, and **peak GPU VRAM**.
- Explicit handling of empty masks and pre-declared harm/failure thresholds before inspecting held-out target results.
