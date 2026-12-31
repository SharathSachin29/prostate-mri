import React, { useEffect, useRef, useState } from "react";
import { Download, Eye, EyeOff, Play, Square, XCircle } from "lucide-react";
import { apiClient } from "../api/client";
import { CardiacClass, useApp } from "../context/AppContext";
import { MethodId } from "../types/api";
import { StatusBadge } from "../components/StatusBadge";

const CLASS_COLORS: Record<CardiacClass, { label: string; rgb: [number, number, number]; hex: string }> = {
  PROSTATE: { label: "Prostate Whole-Gland", rgb: [6, 182, 212], hex: "#06b6d4" },
  LV: { label: "LV (Left Ventricular Blood Pool)", rgb: [239, 68, 68], hex: "#ef4444" },
  MYO: { label: "MYO (Left Ventricular Myocardium)", rgb: [34, 197, 94], hex: "#22c55e" },
  RV: { label: "RV (Right Ventricular Blood Pool)", rgb: [59, 130, 246], hex: "#3b82f6" },
  CUSTOM: { label: "Custom Target", rgb: [20, 184, 166], hex: "#14b8a6" },
};

const OverlayPanel: React.FC<{
  title: string;
  imageSrc: string;
  maskBase64: string | null;
  box: [number, number, number, number] | null;
  showBox: boolean;
  showMask: boolean;
  opacity: number;
  rgb: [number, number, number];
  unavailableText?: string;
}> = ({
  title,
  imageSrc,
  maskBase64,
  box,
  showBox,
  showMask,
  opacity,
  rgb,
  unavailableText,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const baseImg = new Image();
    baseImg.onload = () => {
      canvas.width = baseImg.width;
      canvas.height = baseImg.height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(baseImg, 0, 0);

      const drawBox = () => {
        if (showBox && box) {
          ctx.strokeStyle = "#06b6d4";
          ctx.lineWidth = Math.max(2, Math.round(canvas.width / 256));
          ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
        }
      };

      if (showMask && maskBase64) {
        const maskImg = new Image();
        maskImg.onload = () => {
          const off = document.createElement("canvas");
          off.width = canvas.width;
          off.height = canvas.height;
          const octx = off.getContext("2d");
          if (octx) {
            octx.drawImage(maskImg, 0, 0, canvas.width, canvas.height);
            const imgData = octx.getImageData(0, 0, canvas.width, canvas.height);
            const d = imgData.data;
            for (let i = 0; i < d.length; i += 4) {
              if (d[i] > 127) {
                d[i] = rgb[0];
                d[i + 1] = rgb[1];
                d[i + 2] = rgb[2];
                d[i + 3] = Math.round(255 * opacity);
              } else {
                d[i + 3] = 0;
              }
            }
            octx.putImageData(imgData, 0, 0);
            ctx.drawImage(off, 0, 0);
          }
          drawBox();
        };
        maskImg.src = `data:image/png;base64,${maskBase64}`;
      } else {
        drawBox();
      }
    };
    baseImg.src = imageSrc;
  }, [box, imageSrc, maskBase64, opacity, rgb, showBox, showMask]);

  return (
    <div className="p-3 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-2">
      <div className="text-xs font-semibold truncate">{title}</div>
      {unavailableText && !maskBase64 ? (
        <div className="aspect-square flex items-center justify-center text-center p-4 rounded bg-slate-100 dark:bg-[#151f30] text-xs text-slate-500">
          {unavailableText}
        </div>
      ) : (
        <canvas
          ref={canvasRef}
          className="w-full aspect-square object-contain rounded bg-black border border-slate-200 dark:border-[#223049]"
        />
      )}
    </div>
  );
};

export const SegmentationStudioPage: React.FC = () => {
  const {
    backendOnline,
    activeImageMeta,
    activeSliceSrc,
    activePhase,
    activeSlice,
    activeBox,
    activeClass,
    setActiveClass,
    lastSegResult,
    setLastSegResult,
    addLog,
    refreshAll,
  } = useApp();

  const [selectedModel, setSelectedModel] = useState<string>("B8");
  const [opacity, setOpacity] = useState(0.5);
  const [showMask, setShowMask] = useState(true);
  const [showBox, setShowBox] = useState(true);
  const [running, setRunning] = useState(false);
  const [progressMsg, setProgressMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const isImplementedMethod = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"].includes(selectedModel);

  const handleRun = async () => {
    setErrorMsg(null);
    if (!activeBox) {
      setErrorMsg("Draw or enter a bounding box in Medical Image Viewer first.");
      return;
    }
    if (!isImplementedMethod) {
      setErrorMsg(`Model '${selectedModel}' is not implemented yet.`);
      return;
    }
    if (!backendOnline) {
      setErrorMsg(
        "Backend API is offline. Start FastAPI (`uvicorn backend.main:app`) to execute MedSAM inference."
      );
      return;
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setRunning(true);
    setProgressMsg(`Executing ${selectedModel} on ${activeImageMeta.filename}...`);

    try {
      const res = await apiClient.runSegmentation(
        {
          image_id: activeImageMeta.image_id,
          box: activeBox,
          phase_idx: activePhase,
          slice_idx: activeSlice,
          method: selectedModel as MethodId,
          structure: activeClass,
          tta_steps: 3,
          tta_lr: 5e-4,
          lambda_entropy: 1.0,
          lambda_consistency: 1.0,
          episodic: true,
          allow_demo_adapter: true,
        },
        controller.signal
      );
      setLastSegResult(res);
      setProgressMsg(
        `Completed in ${(res.inference_sec + res.adaptation_sec).toFixed(2)}s (VRAM: ${
          res.gpu_memory_mb ?? "CPU"
        } MiB)`
      );
      addLog("success", `Segmentation ${res.experiment_id} (${res.method}) completed.`);
      await refreshAll();
    } catch (err) {
      const msg =
        err instanceof DOMException && err.name === "AbortError"
          ? "Segmentation request cancelled."
          : err instanceof Error
          ? err.message
          : "Segmentation failed.";
      setErrorMsg(msg);
      setProgressMsg(null);
      addLog("error", msg);
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
  };

  const exportMaskPng = () => {
    const b64 = lastSegResult?.final_mask_base64_png;
    if (!b64) return;
    const a = document.createElement("a");
    a.href = `data:image/png;base64,${b64}`;
    a.download = `safe_medsam_${lastSegResult.method}_mask.png`;
    a.click();
  };

  const exportComparisonImage = () => {
    const canvases = document.querySelectorAll<HTMLCanvasElement>("#studio-grid canvas");
    if (canvases.length === 0) return;
    const w = canvases[0].width || 512;
    const h = canvases[0].height || 512;
    const merged = document.createElement("canvas");
    merged.width = w * canvases.length;
    merged.height = h;
    const ctx = merged.getContext("2d");
    if (!ctx) return;
    canvases.forEach((c, idx) => ctx.drawImage(c, idx * w, 0, w, h));
    const a = document.createElement("a");
    a.href = merged.toDataURL("image/png");
    a.download = `safe_medsam_comparison_${lastSegResult?.method || "preview"}.png`;
    a.click();
  };

  const classRgb = CLASS_COLORS[activeClass].rgb;

  return (
    <div className="space-y-5 max-w-7xl mx-auto">
      {/* Controls Bar */}
      <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
        <label className="space-y-1">
          <span className="text-slate-500 font-medium">Model / Strategy</span>
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="w-full px-2.5 py-2 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
          >
            <option value="B0">1. MedSAM Zero-Shot (B0)</option>
            <option value="B1">2. Source-Trained Adapter (B1)</option>
            <option value="B2">3. MedSAM + Entropy Minimization (B2)</option>
            <option value="B3">4. MedSAM + Prompt Consistency (B3)</option>
            <option value="B4">5. MedSAM + Combined TTA (B4)</option>
            <option value="B5">6. SAFE-MedSAM V1 (Legacy Gate)</option>
            <option value="B6">7. B6 — V1 Gate + Balanced Source Calib</option>
            <option value="B7">8. B7 — Hard Catastrophe Guards Only</option>
            <option value="B8">9. SAFE-MedSAM V2 (B8 — Frozen Source Calib)</option>
            <option value="full_finetune">Full Fine-Tuned MedSAM (Unavailable)</option>
            <option value="nnunet">nnU-Net (Unavailable)</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="text-slate-500 font-medium">Anatomical Class & Colour</span>
          <select
            value={activeClass}
            onChange={(e) => setActiveClass(e.target.value as CardiacClass)}
            className="w-full px-2.5 py-2 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
          >
            {(Object.keys(CLASS_COLORS) as CardiacClass[]).map((k) => (
              <option key={k} value={k}>
                {CLASS_COLORS[k].label}
              </option>
            ))}
          </select>
        </label>

        <div className="space-y-1">
          <div className="flex justify-between text-slate-500 font-medium">
            <span>Mask Opacity</span>
            <span className="font-mono">{Math.round(opacity * 100)}%</span>
          </div>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="w-full accent-cyan-500 mt-2"
          />
          <div className="flex gap-3 pt-1">
            <button
              type="button"
              onClick={() => setShowMask((v) => !v)}
              className="flex items-center gap-1 text-[11px] text-cyan-500"
            >
              {showMask ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
              {showMask ? "Hide Masks" : "Show Masks"}
            </button>
            <button
              type="button"
              onClick={() => setShowBox((v) => !v)}
              className="flex items-center gap-1 text-[11px] text-teal-500"
            >
              <Square className="w-3.5 h-3.5" />
              {showBox ? "Hide Box" : "Show Box"}
            </button>
          </div>
        </div>

        <div className="flex flex-col justify-between gap-2">
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => void handleRun()}
              disabled={running || !isImplementedMethod}
              className="flex-1 px-3 py-2 rounded bg-cyan-600 text-white font-semibold hover:bg-cyan-500 disabled:opacity-50 flex items-center justify-center gap-1.5"
            >
              <Play className="w-3.5 h-3.5" />
              {running ? "Running..." : "Run Segmentation"}
            </button>
            {running && (
              <button
                type="button"
                onClick={handleCancel}
                className="px-3 py-2 rounded bg-rose-600 text-white hover:bg-rose-500 flex items-center gap-1"
              >
                <XCircle className="w-3.5 h-3.5" /> Cancel
              </button>
            )}
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={exportMaskPng}
              disabled={!lastSegResult?.final_mask_base64_png}
              className="flex-1 px-2 py-1.5 rounded border border-slate-300 dark:border-[#223049] disabled:opacity-40 flex items-center justify-center gap-1"
            >
              <Download className="w-3 h-3" /> Export Mask
            </button>
            <button
              type="button"
              onClick={exportComparisonImage}
              className="flex-1 px-2 py-1.5 rounded border border-slate-300 dark:border-[#223049] flex items-center justify-center gap-1"
            >
              <Download className="w-3 h-3" /> Comparison
            </button>
          </div>
        </div>
      </div>

      {/* Banners */}
      {lastSegResult?.is_demonstration && (
        <div className="p-3 rounded-md border border-teal-500/40 bg-teal-500/10 text-teal-700 dark:text-teal-300 text-xs font-semibold flex items-center justify-between">
          <span>{lastSegResult.demonstration_label}</span>
          <StatusBadge status={lastSegResult.safety_decision.status} />
        </div>
      )}
      {progressMsg && (
        <div className="p-2.5 rounded border border-cyan-500/30 bg-cyan-500/10 text-xs text-cyan-700 dark:text-cyan-300">
          {progressMsg}
        </div>
      )}
      {lastSegResult && (
        <div className="p-3 rounded-md border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] text-xs flex flex-wrap items-center gap-4">
          <span className="font-semibold">Method: {lastSegResult.method}</span>
          <StatusBadge status={lastSegResult.safety_decision.status} />
          <span>
            Rollback: <strong>{lastSegResult.safety_decision.rolled_back ? "Yes (restored B1)" : "No"}</strong>
          </span>
          <span>
            Risk Score:{" "}
            <strong>
              {lastSegResult.safety_decision.risk_score != null
                ? lastSegResult.safety_decision.risk_score.toFixed(4)
                : "N/A"}
            </strong>
          </span>
          <span>
            Calibration:{" "}
            <strong>{lastSegResult.safety_decision.calibration_version ?? "default"}</strong>
          </span>
          <span className="text-slate-500">
            Reasons: {lastSegResult.safety_decision.reasons.join(", ")}
          </span>
        </div>
      )}
      {errorMsg && (
        <div className="p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-500 dark:text-rose-300">
          {errorMsg}
        </div>
      )}

      {/* Side-by-Side 4-Panel Comparison */}
      <div id="studio-grid" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <OverlayPanel
          title="1. Original Medical Image"
          imageSrc={activeSliceSrc}
          maskBase64={null}
          box={activeBox}
          showBox={showBox}
          showMask={false}
          opacity={opacity}
          rgb={classRgb}
        />
        <OverlayPanel
          title="2. Original MedSAM (B0)"
          imageSrc={activeSliceSrc}
          maskBase64={lastSegResult?.b0_mask_base64_png ?? null}
          box={activeBox}
          showBox={showBox}
          showMask={showMask}
          opacity={opacity}
          rgb={classRgb}
          unavailableText="Click Run Segmentation to execute MedSAM ViT-B."
        />
        <OverlayPanel
          title="3. Adapted MedSAM (TTA)"
          imageSrc={activeSliceSrc}
          maskBase64={lastSegResult?.adapted_mask_base64_png ?? null}
          box={activeBox}
          showBox={showBox}
          showMask={showMask}
          opacity={opacity}
          rgb={classRgb}
          unavailableText="Select a TTA method (B2–B5) and run segmentation."
        />
        <OverlayPanel
          title="4. SAFE-MedSAM Final Output"
          imageSrc={activeSliceSrc}
          maskBase64={lastSegResult?.final_mask_base64_png ?? null}
          box={activeBox}
          showBox={showBox}
          showMask={showMask}
          opacity={opacity}
          rgb={classRgb}
          unavailableText="Awaiting execution."
        />
      </div>
    </div>
  );
};
