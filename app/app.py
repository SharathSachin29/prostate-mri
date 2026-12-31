"""SAFE-MedSAM Research Prototype Interface (Streamlit).

Run inside Ubuntu WSL:
    /home/sharath_sachin_s/projects/MedSAM-TTA/medsam_env/bin/python -m streamlit run app/app.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.evaluation import compute_dice, compute_hd95, load_adapter_weights
from src.models import (
    SafeMedSAMModel,
    load_medsam_model,
    preprocess_image_for_medsam,
    scale_box_to_1024,
)
from src.preprocessing import extract_cardiac_phase, load_nifti_volume, normalize_mri_slice
from src.safety import SafetyGate, SafetyThresholds

st.set_page_config(page_title="SAFE-MedSAM Research Prototype", layout="wide")


@st.cache_resource
def get_cached_medsam() -> torch.nn.Module:
    return load_medsam_model(freeze_all=True)


def _load_uploaded_nifti_or_image(
    uploaded_file,
    phase_idx: int = 0,
    slice_idx: Optional[int] = None,
) -> Tuple[np.ndarray, Tuple[float, float, float], dict]:
    suffix = "".join(Path(uploaded_file.name).suffixes)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = Path(tmp.name)

    try:
        if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
            vol = load_nifti_volume(tmp_path, canonical=True)
            num_phases = vol.data.shape[3] if vol.data.ndim == 4 else 1
            safe_phase = min(max(0, phase_idx), num_phases - 1)
            vol_3d = extract_cardiac_phase(
                vol.data, safe_phase if vol.data.ndim == 4 else None
            )
            num_slices = vol_3d.shape[2]
            z = num_slices // 2 if slice_idx is None else min(max(0, slice_idx), num_slices - 1)
            sl = normalize_mri_slice(vol_3d[:, :, z], as_uint8=True)
            meta = {
                "is_nifti": True,
                "num_phases": num_phases,
                "num_slices": num_slices,
                "slice_idx": z,
                "spacing": vol.voxel_spacing,
            }
            return sl, vol.voxel_spacing, meta

        img = np.asarray(Image.open(tmp_path).convert("L"))
        meta = {
            "is_nifti": False,
            "num_phases": 1,
            "num_slices": 1,
            "slice_idx": 0,
            "spacing": (1.0, 1.0, 1.0),
        }
        return img, (1.0, 1.0, 1.0), meta
    finally:
        tmp_path.unlink(missing_ok=True)


def _overlay_image(gray_2d: np.ndarray, mask: np.ndarray, color=(255, 60, 60)) -> np.ndarray:
    base = (
        np.repeat(gray_2d[:, :, None], 3, axis=-1)
        if gray_2d.ndim == 2
        else gray_2d[:, :, :3]
    ).astype(np.float32)
    fg = mask > 0
    for c in range(3):
        base[fg, c] = 0.55 * base[fg, c] + 0.45 * color[c]
    return np.clip(base, 0, 255).astype(np.uint8)


def main() -> None:
    paths = get_paths()
    st.title("SAFE-MedSAM — Safety-Aware Test-Time Adaptation Prototype")
    st.warning(
        "**Research-Only Disclaimer:** SAFE-MedSAM is an academic machine learning capstone "
        "prototype (22AIE213, Team 51). It is **not** a clinically validated medical device and "
        "must not be used for clinical diagnosis or patient care."
    )

    tab_infer, tab_results = st.tabs(
        ["Interactive MRI Segmentation & Safety Gate", "Training & Benchmark Dashboard"]
    )

    with tab_infer:
        col_side, col_main = st.columns([1, 2.5])

        with col_side:
            st.subheader("1. Input MRI & Prompt")
            source_choice = st.radio(
                "Input Source",
                ["Demo Sample (img_demo.png)", "Upload MRI (.nii, .nii.gz, .png, .jpg)"],
            )

            uploaded_mri = None
            if source_choice.startswith("Upload"):
                uploaded_mri = st.file_uploader(
                    "Upload Medical MRI", type=["nii", "gz", "png", "jpg", "jpeg"]
                )

            structure = st.selectbox(
                "Anatomical Structure",
                [
                    "Left Ventricular Cavity (LV)",
                    "Left Ventricular Myocardium (MYO)",
                    "Right Ventricular Cavity (RV)",
                    "Custom Target",
                ],
            )

            img_2d: Optional[np.ndarray] = None
            spacing = (1.0, 1.0, 1.0)
            if source_choice.startswith("Demo"):
                demo_p = paths.project_root / "data" / "demo" / "img_demo.png"
                if demo_p.is_file():
                    img_2d = np.asarray(Image.open(demo_p))
            elif uploaded_mri is not None:
                # Probe dimensions first
                if uploaded_mri.name.endswith((".nii", ".nii.gz")):
                    _, spacing, probe = _load_uploaded_nifti_or_image(uploaded_mri)
                    p_idx = (
                        st.slider("Cardiac Phase (T)", 0, probe["num_phases"] - 1, 0)
                        if probe["num_phases"] > 1
                        else 0
                    )
                    z_idx = (
                        st.slider(
                            "Slice Index (Z)",
                            0,
                            probe["num_slices"] - 1,
                            probe["num_slices"] // 2,
                        )
                        if probe["num_slices"] > 1
                        else 0
                    )
                    img_2d, spacing, _ = _load_uploaded_nifti_or_image(
                        uploaded_mri, phase_idx=p_idx, slice_idx=z_idx
                    )
                else:
                    img_2d, spacing, _ = _load_uploaded_nifti_or_image(uploaded_mri)

            if img_2d is not None:
                h, w = img_2d.shape[:2]
                default_box = (
                    (95, 255, 190, 350)
                    if source_choice.startswith("Demo")
                    else (w // 4, h // 4, (3 * w) // 4, (3 * h) // 4)
                )
                x1 = st.slider("Box X min", 0, w - 2, min(default_box[0], w - 2))
                y1 = st.slider("Box Y min", 0, h - 2, min(default_box[1], h - 2))
                x2 = st.slider("Box X max", x1 + 1, w - 1, min(max(default_box[2], x1 + 1), w - 1))
                y2 = st.slider("Box Y max", y1 + 1, h - 1, min(max(default_box[3], y1 + 1), h - 1))

                st.subheader("2. TTA & Safety Settings")
                tta_steps = st.slider("TTA Steps", 1, 10, 3)
                tta_lr = st.select_slider("TTA Learning Rate", [1e-4, 2e-4, 5e-4, 1e-3], value=5e-4)
                max_drift = st.number_input("Max Adapter L2 Drift", value=5.0, min_value=0.01)
                max_fg_chg = st.number_input("Max Rel. FG Area Change", value=0.60, min_value=0.01)

                gt_file = st.file_uploader(
                    "Optional Ground-Truth Mask (for evaluation only)",
                    type=["png", "nii", "gz"],
                )
                run_btn = st.button("Run B0 / B1 / TTA / SAFE-MedSAM", type="primary")
            else:
                run_btn = False

        with col_main:
            if img_2d is None:
                st.info("Select the demo image or upload a NIfTI/PNG MRI slice to begin.")
            else:
                fig_in, ax_in = plt.subplots(figsize=(5, 5))
                ax_in.imshow(img_2d, cmap="gray")
                ax_in.add_patch(
                    plt.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1, edgecolor="cyan", facecolor="none", lw=2
                    )
                )
                ax_in.set_title(f"Input Slice ({w}x{h}) — {structure}")
                ax_in.axis("off")
                st.pyplot(fig_in)
                plt.close(fig_in)

                if run_btn:
                    with st.spinner("Running MedSAM ViT-B, Adapter, TTA, and Safety Gate..."):
                        medsam = get_cached_medsam()
                        device = next(medsam.parameters()).device

                        adapter_ckpt = paths.checkpoints_dir / "adapter_best.pth"
                        b0_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
                        src_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
                        if adapter_ckpt.is_file():
                            load_adapter_weights(src_model, adapter_ckpt)
                            st.success(f"Loaded trained adapter checkpoint: `{adapter_ckpt.name}`")
                        else:
                            st.warning(
                                "No trained `checkpoints/adapter_best.pth` found yet. "
                                "B1 uses identity-initialized adapter weights."
                            )

                        img_1024, (orig_h, orig_w) = preprocess_image_for_medsam(
                            img_2d, cast_uint8=True
                        )
                        box_1024 = scale_box_to_1024([x1, y1, x2, y2], orig_h, orig_w)
                        box_t = torch.from_numpy(box_1024).to(device)

                        with torch.no_grad():
                            emb = src_model.encode_image(img_1024.to(device))
                            b0_out = b0_model.forward_from_embeddings(
                                emb, box_t, output_size=(orig_h, orig_w)
                            )
                            b0_mask = (torch.sigmoid(b0_out["logits"]).squeeze().cpu().numpy() > 0.5).astype(np.uint8)

                            b1_out = src_model.forward_from_embeddings(
                                emb, box_t, output_size=(orig_h, orig_w)
                            )
                            b1_mask = (torch.sigmoid(b1_out["logits"]).squeeze().cpu().numpy() > 0.5).astype(np.uint8)

                        tta = EpisodicTTAAdapter(
                            src_model,
                            TTAConfig(num_steps=tta_steps, lr=float(tta_lr), episodic=True),
                        )
                        tta_res = tta.adapt_case(
                            emb, box_1024.squeeze(0).tolist(), output_size=(orig_h, orig_w)
                        )
                        b4_mask = tta_res["post_mask"]

                        gate = SafetyGate(
                            SafetyThresholds(
                                max_adapter_drift=float(max_drift),
                                max_relative_fg_change=float(max_fg_chg),
                            )
                        )
                        safe_res = gate.apply(tta, tta_res)
                        b5_mask = safe_res["final_mask"]
                        decision = safe_res["decision"]

                    # Display predictions
                    c1, c2, c3, c4 = st.columns(4)
                    c1.image(_overlay_image(img_2d, b0_mask, (0, 200, 255)), caption="B0: Pretrained MedSAM")
                    c2.image(_overlay_image(img_2d, b1_mask, (0, 255, 120)), caption="B1: Source Adapter")
                    c3.image(_overlay_image(img_2d, b4_mask, (255, 180, 0)), caption="B4: Adapted (No Gate)")
                    c4.image(_overlay_image(img_2d, b5_mask, (255, 60, 60)), caption="B5: SAFE-MedSAM Final")

                    # Safety status & adaptation loss
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Safety Decision", "ACCEPTED" if decision.accepted else "REJECTED")
                    m2.metric("Rollback Triggered", "YES" if decision.rolled_back else "NO")
                    m3.metric("Reasons", ", ".join(decision.reasons))

                    st.json(decision.indicators)

                    if tta_res["loss_history"]:
                        df_loss = pd.DataFrame(tta_res["loss_history"])
                        st.line_chart(df_loss.set_index("step")[["total_loss", "entropy_loss", "consistency_loss"]])

                    if gt_file is not None:
                        gt_arr, _, _ = _load_uploaded_nifti_or_image(gt_file)
                        gt_bin = (gt_arr > 0).astype(np.uint8)
                        if gt_bin.shape == b5_mask.shape:
                            rows = []
                            for label, pred in [("B0", b0_mask), ("B1", b1_mask), ("B4", b4_mask), ("B5", b5_mask)]:
                                rows.append(
                                    {
                                        "Method": label,
                                        "Dice": round(compute_dice(pred, gt_bin)["dice"], 4),
                                        "2D_HD95_mm": round(
                                            compute_hd95(pred, gt_bin, voxel_spacing=spacing[:2])["hd95"], 3
                                        ),
                                    }
                                )
                            st.subheader("Ground-Truth Evaluation (Uploaded Mask)")
                            st.dataframe(pd.DataFrame(rows), use_container_width=True)
                        else:
                            st.error(f"GT shape {gt_bin.shape} != image shape {b5_mask.shape}")

    with tab_results:
        st.subheader("Actual Training & Evaluation Artifacts")
        hist_csv = paths.checkpoints_dir / "training_history.csv"
        curve_png = paths.figures_dir / "training_curves.png"
        if hist_csv.is_file():
            st.dataframe(pd.read_csv(hist_csv), use_container_width=True)
        else:
            st.info("No `checkpoints/training_history.csv` found yet (awaiting source-domain training).")

        if curve_png.is_file():
            st.image(str(curve_png), caption="Training & Validation Curves")

        eval_summaries = sorted(paths.metrics_dir.rglob("method_comparison_summary.csv"))
        if eval_summaries:
            for sp in eval_summaries:
                st.write(f"**{sp.parent.name}**: `{sp}`")
                st.dataframe(pd.read_csv(sp), use_container_width=True)
                comp_png = sp.parent / "b0_b5_comparison.png"
                if comp_png.is_file():
                    st.image(str(comp_png))
        else:
            st.info("No evaluation summary tables found yet in `results/metrics/`.")


if __name__ == "__main__":
    main()
